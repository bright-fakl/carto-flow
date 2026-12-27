"""
A state of a flow cartogram: the points of the internal map and the rings through them.

Snapshots hold states instead of polygons. The arrangement of the vertices (:class:`~carto_flow._map.layout.Layout`) is
one object for all states that share it, so a state costs its points, and on the sphere the areas and turns that the
points leave open. Polygons are built when they are asked for: in the computed coordinates (:meth:`State.geometries`),
and on the sphere in longitude and latitude (:meth:`State.lonlat_polygons`).

:func:`resample` gives states with different vertices one vertex set, :func:`blend` makes a state between two, and
:func:`curve` adds drawing points along the shortest paths of a state of the sphere.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .._map import Map, cylinder, sphere
from .._map.layout import Layout
from .._map.view import _distance_off, view

__all__ = ["State", "blend", "curve", "drawing_pieces", "mark_added", "mark_points", "resample"]

_SPHERE = 4.0 * np.pi
_MOST_PIECES = 4096
# Distance of unit vectors within which a point of the state is a point of the map that was read.
_SAME = 1e-9


@dataclass(frozen=True, eq=False)
class State:
    """Positions of the points of a map and what the positions leave open.

    Attributes
    ----------
    layout : Layout
        The rings, with their closing vertex, and their polygons and regions.
    points : numpy.ndarray
        Positions, ``(n, 2)`` in the plane and unit vectors ``(n, 3)`` on the sphere.
    added_from, added_to, added_at : numpy.ndarray
        The marks of the added points, as in :class:`~carto_flow._map.map.Map`.
    ring_areas, x0, outline : numpy.ndarray or None
        On the sphere: the area on the left of every ring, the turn of the earth of its first vertex, and which rings
        are outlines. None in the plane.
    """

    layout: Layout
    points: NDArray[np.float64]
    added_from: NDArray[np.int64]
    added_to: NDArray[np.int64]
    added_at: NDArray[np.float64]
    ring_areas: NDArray[np.float64] | None = None
    x0: NDArray[np.float64] | None = None
    outline: NDArray[np.bool_] | None = None

    def __deepcopy__(self, memo: dict) -> State:
        return self  # a state is not changed

    @classmethod
    def of(cls, regions: Any) -> State:
        """The state of the regions of a morph."""
        vertex_set = regions.vertex_set
        layout = vertex_set.layout
        points = np.array(regions.points)
        marks = (vertex_set.added_from, vertex_set.added_to, vertex_set.added_at)
        coords = regions.coords
        if not np.array_equal(points[layout.vertex], coords):  # vertices of one point were moved apart
            layout, points, marks = _separated(layout, coords, marks)
        if not regions.on_sphere:
            return cls(layout, points, *marks)
        return cls(layout, points, *marks, regions.ring_areas.copy(), regions.x0.copy(), regions.outline)

    @property
    def on_sphere(self) -> bool:
        return self.ring_areas is not None

    @property
    def coords(self) -> NDArray[np.float64]:
        """Positions of the vertices of the rings, one per vertex of the layout."""
        return np.take(self.points, self.layout.vertex, axis=0)

    @property
    def n_regions(self) -> int:
        return len(self.layout.region_offsets) - 1

    def geometries(self) -> list[Any]:
        """The regions in the computed coordinates: the plane, or the equal-area plane of the sphere."""
        if not self.on_sphere:
            return list(self.layout.polygons(self.coords))
        assert self.ring_areas is not None and self.x0 is not None and self.outline is not None  # noqa: S101
        rings = cylinder.Rings(self.points, self.layout, self.outline, self.ring_areas)
        xy = cylinder.unroll(cylinder.from_unit(self.coords), self.layout.ring_offsets, self.x0)
        return cylinder.polygons(rings, xy, self.x0)

    def regions(self) -> Any:
        """The regions of a morph that continues from this state."""
        from ._regions import PlaneRegions, SphereRegions, VertexSet

        vertex_set = VertexSet(self.layout, self.added_from, self.added_to, self.added_at)
        if not self.on_sphere:
            plane_regions = PlaneRegions(self.geometries())
            plane_regions.restore_vertex_set(vertex_set, self.coords)
            plane_regions.points = self.points
            return plane_regions
        assert self.ring_areas is not None and self.x0 is not None and self.outline is not None  # noqa: S101
        out = SphereRegions(cylinder.Rings(self.points, self.layout, self.outline, self.ring_areas))
        out.vertex_set = vertex_set
        out.x0 = self.x0.copy()
        return out

    def map(self) -> Map:
        """The map of a state of the sphere."""
        ring_vertices, ring_offsets = self.layout.rings()
        return Map(
            surface=sphere,
            points=self.points,
            ring_vertices=ring_vertices,
            ring_offsets=ring_offsets,
            ring_polygon=self.layout.ring_polygon,
            polygon_region=self.layout.polygon_region,
            n_regions=self.n_regions,
            added_from=self.added_from,
            added_to=self.added_to,
            added_at=self.added_at,
            everywhere=np.diff(self.layout.region_offsets) == 0,
        )

    def lonlat_polygons(self) -> NDArray[np.object_]:
        """A state of the sphere in longitude and latitude, cut at longitude 180 and closed along the poles.

        The polygons have the points of the state, those of the cuts, and points where straight edges would cross
        although the shortest paths do not; their edges are straight in longitude and latitude.
        """
        assert self.ring_areas is not None  # noqa: S101
        map_ = self.map()
        region = self.layout.polygon_region[self.layout.ring_polygon]
        areas = np.bincount(region, self.ring_areas, minlength=self.n_regions)
        areas[map_.everywhere] = _SPHERE
        return view(map_, areas=areas)

    def on_layout(self, layout: Layout, coords: NDArray) -> State:
        """The state with the vertices *coords* of another arrangement of the same rings, without marks."""
        if self.on_sphere:
            coords = coords / np.linalg.norm(coords, axis=1)[:, None]
        points, vertex = np.unique(coords, axis=0, return_inverse=True)
        n = len(points)
        return replace(
            self,
            layout=replace(layout, vertex=vertex.ravel().astype(np.int64)),
            points=points,
            added_from=np.full(n, -1),
            added_to=np.full(n, -1),
            added_at=np.zeros(n),
        )


def _separated(layout: Layout, coords: NDArray, marks: tuple) -> tuple[Layout, NDArray, tuple]:
    """Points for vertices at *coords*, where vertices of one point are at different places. Marks go with them."""
    added_from, added_to, added_at = marks
    points, first, vertex = np.unique(coords, axis=0, return_index=True, return_inverse=True)
    vertex = vertex.ravel().astype(np.int64)
    old = layout.vertex[first]
    new_of_old = np.full(len(added_from), -1)
    new_of_old[layout.vertex] = vertex
    start = np.where(added_from[old] >= 0, new_of_old[added_from[old]], -1)
    end = np.where(added_to[old] >= 0, new_of_old[added_to[old]], -1)
    return replace(layout, vertex=vertex), points, (start, end, added_at[old])


def resample(states: Sequence[State], positions: Sequence[NDArray]) -> list[State]:
    """Give states of the same rings one vertex set.

    ``positions[i]`` has one number per vertex of ``states[i]``, increasing: the index of an input vertex, and a number
    between the indices of its neighbors for a vertex that was added. Every state gets the vertices at the union of the
    positions, each on its own edges, so that it keeps its shape.
    """
    offsets = [s.layout.ring_offsets for s in states]
    start = positions[0][offsets[0][:-1]]
    end = positions[0][offsets[0][1:] - 1]
    for ring_offsets, position in zip(offsets[1:], positions[1:], strict=True):
        if not (
            np.array_equal(position[ring_offsets[:-1]], start) and np.array_equal(position[ring_offsets[1:] - 1], end)
        ):
            raise ValueError("the states do not have the rings of the same input")
    union = np.unique(np.concatenate(positions))
    ring = np.searchsorted(start, union, side="right") - 1
    ring_offsets = np.concatenate([[0], np.cumsum(np.bincount(ring, minlength=len(start)))]).astype(np.int64)
    out = []
    for state, position in zip(states, positions, strict=True):
        coords = state.coords
        between = np.column_stack([np.interp(union, position, coords[:, k]) for k in range(coords.shape[1])])
        layout = replace(state.layout, ring_offsets=ring_offsets)
        out.append(state.on_layout(layout, between))
    return out


def same_vertices(a: State, b: State) -> bool:
    """Whether two states have the same rings with the same numbers of vertices."""
    return all(
        np.array_equal(getattr(a.layout, name), getattr(b.layout, name))
        for name in ("ring_offsets", "polygon_offsets", "region_offsets")
    )


def blend(a: State, b: State, t: float) -> list[Any]:
    """The polygons, in the computed coordinates, of the state at the fraction *t* between two states with the same
    vertices: straight from vertex to vertex in the plane, and along the sphere on the sphere.
    """
    coords = (1.0 - t) * a.coords + t * b.coords
    if not a.on_sphere:
        return list(a.layout.polygons(coords))
    assert a.ring_areas is not None and b.ring_areas is not None  # noqa: S101
    assert a.x0 is not None and b.x0 is not None and a.outline is not None  # noqa: S101
    coords /= np.linalg.norm(coords, axis=1)[:, None]
    offsets = a.layout.ring_offsets
    # the area that the outline of the frame leaves open is the one closest to the areas of the two states
    near = (1.0 - t) * a.ring_areas + t * b.ring_areas
    left = cylinder.ring_areas(coords, np.arange(len(coords)), offsets)
    areas = left + _SPHERE * np.round((near - left) / _SPHERE)
    x0 = (1.0 - t) * a.x0 + t * b.x0
    xy = cylinder.unroll(cylinder.from_unit(coords), offsets, x0)
    rings = cylinder.Rings(coords, a.layout, a.outline, areas)
    return cylinder.polygons(rings, xy, x0)


def _edges(state: State) -> NDArray[np.int64]:
    """Index of the first vertex of every edge of the rings."""
    offsets = state.layout.ring_offsets
    ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    return np.flatnonzero(ring[:-1] == ring[1:])


def drawing_pieces(states: Sequence[State], tolerance: float) -> NDArray[np.int64]:
    """Number of pieces of the edge at every vertex of states of the sphere with the same vertices.

    With its points added, the straight lines in longitude and latitude of an edge are within *tolerance*, in meters,
    of its shortest path in every state. 1 at the last vertex of a ring.
    """
    edges = _edges(states[0])
    pieces = np.ones(len(states[0].layout.vertex), dtype=np.int64)
    for state in states:
        coords = state.coords
        lonlat = sphere.to_lonlat(coords)
        todo = edges
        while len(todo):
            a, b = todo, todo + 1
            off = _distance_off(coords[a], coords[b], lonlat[a], lonlat[b], pieces[todo])
            todo = todo[(off > tolerance) & (pieces[todo] < _MOST_PIECES)]
            pieces[todo] *= 2
    return pieces


def curve(state: State, pieces: NDArray) -> State:
    """A state of the sphere with the drawing points of :func:`drawing_pieces` on the shortest paths of its edges."""
    if not (pieces > 1).any():
        return state
    coords = state.coords
    offsets = state.layout.ring_offsets
    source = np.repeat(np.arange(len(pieces)), pieces)
    k = np.arange(len(source)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    out = coords[source]
    added = np.flatnonzero(k > 0)
    edge = source[added]
    a, b = coords[edge], coords[edge + 1]
    # every edge from its lower end, so that the two rings of a border get the same points
    swap = np.zeros(len(edge), dtype=bool)
    undecided = np.ones(len(edge), dtype=bool)
    for axis in range(3):
        swap |= undecided & (a[:, axis] > b[:, axis])
        undecided &= a[:, axis] == b[:, axis]
    low, high = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    count = np.where(swap, pieces[edge] - k[added], k[added])
    out[added] = sphere.interpolate(low, high, count / pieces[edge])
    ring_offsets = np.concatenate([[0], np.cumsum(pieces)])[offsets].astype(np.int64)
    return state.on_layout(replace(state.layout, ring_offsets=ring_offsets), out)


def mark_added(state: State, map_: Map) -> State:
    """The state with the marks of the added points of *map_*, a map of the sphere read from the same input."""
    added = np.flatnonzero(map_.added)
    if not len(added):
        return state
    start, end = map_.points[map_.added_from[added]], map_.points[map_.added_to[added]]
    return mark_points(state, map_.points[added], start, end, map_.added_at[added], _SAME)


def mark_points(state: State, position: NDArray, start: NDArray, end: NDArray, at: NDArray, tolerance: float) -> State:
    """The state with its points at *position* marked as added at the fraction *at* of the edge from *start* to *end*."""
    tree = cKDTree(state.points)

    def find(positions: NDArray) -> NDArray:
        distance, found = tree.query(positions)
        return np.where(distance <= tolerance, found, -1)

    point, one, other = find(position), find(start), find(end)
    known = (point >= 0) & (one >= 0) & (other >= 0)
    added_from, added_to, added_at = state.added_from.copy(), state.added_to.copy(), state.added_at.copy()
    added_from[point[known]] = one[known]
    added_to[point[known]] = other[known]
    added_at[point[known]] = at[known]
    return replace(state, added_from=added_from, added_to=added_to, added_at=added_at)
