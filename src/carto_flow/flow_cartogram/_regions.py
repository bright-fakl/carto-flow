"""The regions of a morph, on the internal map (:mod:`carto_flow._map`).

The state of the morph is the positions of the points of a map: a point that neighbors share is moved once. Areas,
density and the repair of crossings run along the rings in the layout of the input, so the polygons of every state have
the vertices of the input, one for one, plus those that a validity method adds (on the sphere also those that close a
ring around a pole).

Classes
-------
PlaneRegions
    The map of a morph in the plane and the current positions of its points.
SphereRegions
    The same on the sphere: points are unit vectors and an edge is the shortest path between them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np
from numba import njit
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .._map import Map, cylinder, read_polygons, sphere
from .._map.layout import Layout
from ..geo_utils.crossings import SegmentGrid, segment_starts
from ..geo_utils.geometry import _compute_complex_polygon_areas_serial
from ..geo_utils.plane import RADIUS
from ._sphere import border_fields, move_points, sphere_trig
from .density import compute_density_field_from_geometries, exact_density_of_rings
from .displacement import displace_coords_numba
from .grid import Grid
from .validity import InsertionRound, RemovalRound

__all__ = ["PlaneRegions", "SphereRegions", "VertexSet"]

_SPHERE = 4.0 * np.pi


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


class _Regions:
    """What the plane and the sphere share: the vertices of the rings, their points and the changes of the vertex set.

    Attributes
    ----------
    points : numpy.ndarray
        Current positions of the points of the map. After :attr:`coords` is assigned, they are taken from it when
        they are read.
    vertex_set : VertexSet
        The vertices of the rings, which only a validity method changes.
    """

    vertex_set: VertexSet
    _points: NDArray[np.float64] | None
    _coords: NDArray[np.float64] | None

    @property
    def layout(self) -> Layout:
        """The vertices of the rings, in the order of the input."""
        return self.vertex_set.layout

    @property
    def points(self) -> NDArray[np.float64]:
        """Current positions of the points of the map."""
        if self._points is None:
            coords = self.coords
            points = np.empty((len(self.vertex_set.added_from), coords.shape[1]))
            points[self.layout.vertex] = coords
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
        """Positions of the vertices of the rings, one per vertex of the layout."""
        if self._coords is None:
            self._coords = np.take(self.points, self.layout.vertex, axis=0)
        return self._coords

    @coords.setter
    def coords(self, value: NDArray) -> None:
        # the points are read from the vertices when needed: not after every step of a mesh
        self._coords = value
        self._points = None
        self.invalidate_cache()

    def invalidate_cache(self) -> None:
        """Forget what was computed for the last positions."""

    def state(self) -> Any:
        """What the positions of the vertices do not say about a state; None in the plane."""
        return None

    def restore(self, state: Any) -> None:
        """Return to what :meth:`state` gave."""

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

    def _set_vertex_set(self, vertex_set: VertexSet) -> None:
        self.vertex_set = vertex_set
        self._coords = None
        self.invalidate_cache()


class PlaneRegions(_Regions):
    """The regions of a morph in the plane.

    Parameters
    ----------
    geometries : sequence of Polygon or MultiPolygon
        The regions at the start of the morph.
    """

    #: Positions are in the plane: see :class:`SphereRegions` for the sphere.
    on_sphere = False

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
        self._coords = None
        self.invalidate_cache()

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

    def displace(self, grid: Grid, vx: NDArray, vy: NDArray, dt: float) -> None:
        """Move the points one step of length *dt* with the velocity field."""
        self.points = self.move(self.points, grid, vx, vy, dt)

    @staticmethod
    def move(points: NDArray, grid: Grid, vx: NDArray, vy: NDArray, dt: float) -> NDArray:
        """Points moved one step of length *dt* with the velocity field."""
        return displace_coords_numba(
            points, grid.x_coords, grid.y_coords, vx, vy, dt, grid.dx, grid.dy, use_parallel=False
        )

    @staticmethod
    def segments(coords: NDArray, ring_offsets: NDArray | None = None, *, starts: NDArray | None = None) -> SegmentGrid:
        """The segments of rings, for the test of crossings."""
        return SegmentGrid(coords, ring_offsets, starts=starts)

    @staticmethod
    def length_unit(grid: Grid) -> float:
        """The length of a cell, in the units of :attr:`coords`."""
        return float(min(grid.dx, grid.dy))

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


class SphereSegments:
    """The segments of rings on the sphere, for the test of crossings; the queries of
    :class:`~carto_flow.geo_utils.crossings.SegmentGrid`.
    """

    def __init__(self, coords: NDArray, ring_offsets: NDArray | None = None, *, starts: NDArray | None = None) -> None:
        self.coords = coords
        self.starts: NDArray = segment_starts(cast(NDArray, ring_offsets)) if starts is None else starts
        ends = np.concatenate([coords[self.starts], coords[self.starts + 1]])
        # as one value per row, which sorts much faster than rows
        _, first, vertex = np.unique(ends.view(np.dtype((np.void, 24))), return_index=True, return_inverse=True)
        points = ends[first]
        a, b = np.split(vertex.ravel(), 2)
        key, edge = np.unique(np.minimum(a, b) * len(points) + np.maximum(a, b), return_inverse=True)
        #: the distinct edges, and for every segment which of them it is
        self._points, self._edges, self._edge = points, np.column_stack(np.divmod(key, len(points))), edge.ravel()

    def crossing_mask(self) -> NDArray[np.bool_]:
        """True for a segment that crosses another one."""
        flag = np.zeros(len(self._edges), dtype=bool)
        flag[sphere.crossing_edges(self._points, self._edges[:, 0], self._edges[:, 1]).ravel()] = True
        return flag[self._edge]

    def with_identical(self, mask: NDArray) -> NDArray[np.bool_]:
        """*mask* plus every segment with the same two end points as a segment of *mask*."""
        flag = np.zeros(len(self._edges), dtype=bool)
        flag[self._edge[mask]] = True
        return flag[self._edge]

    def neighborhood(self, mask: NDArray) -> NDArray[np.bool_]:
        """The segments near those of *mask*, which can come to cross them after a split."""
        a, b = self.coords[self.starts], self.coords[self.starts + 1]
        center = 0.5 * (a + b)
        half = 0.5 * np.linalg.norm(b - a, axis=1)
        out = np.array(mask, dtype=bool)
        if out.any():
            radius = 3.0 * (half[out] + np.median(half))
            for found in cKDTree(center).query_ball_point(center[mask], radius):
                out[found] = True
        return out


class SphereRegions(_Regions):
    """The regions of a morph on the sphere.

    The points are unit vectors and an edge is the shortest path between its two points. The points fix the area of a ring
    up to whole spheres; it is followed from state to state.

    Parameters
    ----------
    rings : carto_flow._map.cylinder.Rings
        The rings at the start; :meth:`from_plane` reads them from polygons in the plane of the sphere.
    """

    on_sphere = True

    def __init__(self, rings: cylinder.Rings) -> None:
        n = len(rings.points)
        self.outline = rings.outline
        self.ring_areas = rings.areas.copy()
        self.n_regions = len(rings.layout.region_offsets) - 1
        self._points = rings.points
        self.vertex_set = VertexSet(rings.layout, np.full(n, -1), np.full(n, -1), np.zeros(n))
        self._coords = None
        first = rings.layout.ring_offsets[:-1]
        #: the x of the first vertex of every ring, which keeps the ring on its turn of the earth from state to state
        self.x0 = cylinder.from_unit(self.coords[first])[:, 0]
        self.invalidate_cache()

    @classmethod
    def from_plane(cls, geometries: Any) -> SphereRegions:
        """The regions given as polygons in the plane of the sphere."""
        return cls(cylinder.read_plane(geometries))

    @classmethod
    def from_map(cls, map_: Map) -> SphereRegions:
        """The regions of a map of the sphere."""
        return cls(cylinder.from_map(map_))

    @property
    def coords(self) -> NDArray[np.float64]:
        """Unit vectors of the vertices of the rings, one per vertex of the layout."""
        if self._coords is None:
            self._coords = np.take(self.points, self.layout.vertex, axis=0)
        return self._coords

    @coords.setter
    def coords(self, value: NDArray) -> None:
        self._coords = value
        self._points = None
        self._follow()

    def _follow(self) -> None:
        """The areas and the turn of every ring at new positions, from those at the last ones."""
        coords, offsets = self.coords, self.ring_offsets
        left = cylinder.ring_areas(coords, np.arange(len(coords)), offsets)
        self.ring_areas = left + _SPHERE * np.round((self.ring_areas - left) / _SPHERE)
        first = coords[offsets[:-1]]
        x = cylinder.from_unit(first)[:, 0]
        turned = x + cylinder.TURN * np.round((self.x0 - x) / cylinder.TURN)
        self.x0 = np.where(np.hypot(first[:, 0], first[:, 1]) > 1e-12, turned, self.x0)
        self.invalidate_cache()

    def displace(self, grid: Grid, ve: NDArray, vn: NDArray, dt: float) -> None:
        """Move the points on the sphere with the velocity ``(ve, vn)`` east and north at the cell centers."""
        self.points = self.move(self.points, grid, ve, vn, dt)
        self._follow()

    @staticmethod
    def move(points: NDArray, grid: Grid, ve: NDArray, vn: NDArray, dt: float) -> NDArray:
        """Unit vectors moved on the sphere."""
        return move_points(points, ve, vn, sphere_trig(grid), dt)

    segments = SphereSegments

    @staticmethod
    def length_unit(grid: Grid) -> float:
        """The length of a cell at the equator, in the units of :attr:`coords`."""
        return float(min(grid.dx, grid.dy)) / RADIUS

    def state(self) -> tuple[NDArray, NDArray]:
        """The areas and turns followed with the positions, to return to them with :meth:`restore`."""
        return self.ring_areas.copy(), self.x0.copy()

    def restore(self, state: tuple[NDArray, NDArray]) -> None:
        """Return to a state of :meth:`state`, after the positions of that state have been set."""
        self.ring_areas, self.x0 = (part.copy() for part in state)
        self.invalidate_cache()

    def invalidate_cache(self) -> None:
        self._geometries: list[Any] | None = None

    def unit_areas(self, ring_unit: NDArray, n_units: int) -> NDArray[np.float64]:
        """Area in square meters of every unit, a set of rings such as a region (:attr:`ring_region`) or a polygon
        (:attr:`ring_polygon`).
        """
        areas: NDArray = np.bincount(ring_unit, self.ring_areas, minlength=n_units) * RADIUS**2
        return areas

    @property
    def ring_polygon(self) -> NDArray[np.int64]:
        """Polygon of every ring."""
        return self.layout.ring_polygon

    @property
    def ring_region(self) -> NDArray[np.int64]:
        """Region of every ring."""
        return self.layout.polygon_region[self.layout.ring_polygon]

    def compute_areas(self, use_parallel: bool = False) -> NDArray[np.float64]:
        """Area of every region on the sphere. A region without any border covers the sphere."""
        areas = self.unit_areas(self.ring_region, self.n_regions)
        areas[np.diff(self.layout.region_offsets) == 0] = _SPHERE * RADIUS**2
        return areas

    #: the areas the density is defined with
    density_areas = compute_areas

    def _rings(self) -> cylinder.Rings:
        return cylinder.Rings(self.points, self.layout, self.outline, self.ring_areas)

    def _plane(self, split_parts: bool) -> list[Any]:
        xy = cylinder.unroll(cylinder.from_unit(self.coords), self.ring_offsets, self.x0)
        return cylinder.polygons(self._rings(), xy, self.x0, split_parts)

    def geometries(self) -> list[Any]:
        """The regions as polygons in the plane of the sphere, rings around a pole closed along it."""
        if self._geometries is None:
            self._geometries = self._plane(False)
        return list(self._geometries)

    def polygons(self) -> list[Any]:
        """Every polygon of every region as a geometry in the plane, in the order of :attr:`ring_polygon`."""
        return self._plane(True)

    def subset(self, polygons: NDArray, counts: NDArray, single: NDArray) -> SphereRegions:
        """The regions made of the given polygons, the next ``counts[g]`` for region ``g``."""
        layout = self.layout
        rings = np.concatenate([np.arange(layout.polygon_offsets[p], layout.polygon_offsets[p + 1]) for p in polygons])
        sizes = np.diff(layout.ring_offsets)[rings]
        vertices = np.concatenate([np.arange(layout.ring_offsets[r], layout.ring_offsets[r + 1]) for r in rings])
        used, vertex = np.unique(layout.vertex[vertices], return_inverse=True)
        part = Layout(
            vertex=vertex.ravel().astype(np.int64),
            ring_offsets=np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
            polygon_offsets=np.concatenate([[0], np.cumsum(np.diff(layout.polygon_offsets)[polygons])]).astype(
                np.int64
            ),
            region_offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            single=np.asarray(single, dtype=bool),
            reversed_rings=layout.reversed_rings[rings],
        )
        out = SphereRegions(cylinder.Rings(self.points[used], part, self.outline[rings], self.ring_areas[rings]))
        out.x0 = self.x0[rings]
        return out

    def place(self, coords: NDArray, factors: NDArray) -> None:
        """Put the vertices at *coords*, where the area of every ring is about ``factors`` times the last one.

        Vertices of one point that are put at different places become different points.
        """
        points: NDArray = np.empty((len(self.vertex_set.added_from), 3))
        points[self.layout.vertex] = coords
        if not np.array_equal(points[self.layout.vertex], coords):
            unique: Any = np.unique(coords, axis=0, return_index=True, return_inverse=True)
            points, first, vertex = unique[0], unique[1], unique[2].ravel().astype(np.int64)
            old, marks = self.layout.vertex[first], self.vertex_set
            number = np.full(len(marks.added_from), -1)
            number[self.layout.vertex] = vertex
            self.vertex_set = VertexSet(
                replace(self.layout, vertex=vertex),
                np.where(marks.added_from[old] >= 0, number[marks.added_from[old]], -1),
                np.where(marks.added_to[old] >= 0, number[marks.added_to[old]], -1),
                marks.added_at[old],
            )
        self.ring_areas = self.ring_areas * factors
        self._points = points
        self._coords = coords
        self._follow()

    def density(
        self,
        values: NDArray,
        mean_density: float,
        grid: Grid,
        rasterization: str = "exact",
        use_parallel: bool = False,
        n_jobs: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Density of every grid cell (longitude and latitude), and the index of the region that covers most of it
        (-1: none). The cells are filled from the borders, exactly; the other arguments are those of the plane.
        """
        areas = self.compute_areas()
        ok = areas > 0
        density = np.where(ok, np.asarray(values, dtype=float) / np.where(ok, areas, 1.0), 0.0)
        rings = np.arange(len(self.ring_offsets) - 1)
        rho, cover, owner = border_fields(
            self.coords,
            self.ring_offsets,
            self.layout.polygon_offsets[self.layout.region_offsets],
            rings,
            areas / RADIUS**2,
            density,
            grid.sx,
            grid.sy,
        )
        rho += np.clip(1.0 - cover, 0.0, 1.0) * mean_density
        owner[cover < 0.5] = -1
        return rho, owner

    def polygon_cells(self, grid: Grid) -> NDArray:
        """For every grid cell that polygons cover by half or more, the one that covers most of it, numbered as by
        :attr:`ring_polygon`; -1 elsewhere.
        """
        n = len(self.layout.polygon_offsets) - 1
        _, cover, owner = border_fields(
            self.coords,
            self.ring_offsets,
            self.layout.polygon_offsets,
            np.arange(len(self.ring_offsets) - 1),
            self.unit_areas(self.ring_polygon, n) / RADIUS**2,
            np.ones(n),
            grid.sx,
            grid.sy,
        )
        owner[cover < 0.5] = -1  # several polygons can share a cell, none of them with half of it
        return owner

    def unit_vectors(self, ring_unit: NDArray, n_units: int) -> NDArray[np.float64]:
        """For every unit, the integral of the unit vector over it (area in steradians times centroid)."""
        coords, offsets = self.coords, self.ring_offsets
        ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        start = np.flatnonzero(ring[:-1] == ring[1:])
        a, b = coords[start], coords[start + 1]
        cross = np.cross(a, b)
        norm = np.linalg.norm(cross, axis=1)
        angle = np.arctan2(norm, np.einsum("ij,ij->i", a, b))
        part = 0.5 * angle / np.where(norm > 1e-15, norm, np.inf)
        unit = ring_unit[ring[start]]
        return np.column_stack([np.bincount(unit, part * cross[:, k], n_units) for k in range(3)])

    def longest_edge(self) -> float:
        """Length of the longest edge in meters, along the chord."""
        coords, offsets = self.coords, self.ring_offsets
        ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        start = np.flatnonzero(ring[:-1] == ring[1:])
        if not len(start):
            return 0.0
        return float(RADIUS * np.linalg.norm(coords[start + 1] - coords[start], axis=1).max())
