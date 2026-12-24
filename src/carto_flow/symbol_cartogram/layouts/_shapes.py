"""Regions on the sphere, as the sphere modes of the symbol and tile layouts measure them.

A :class:`SphereShape` holds the rings of the internal map that bound a region, or several regions. Everything is
measured on the sphere: distances are great-circle angles in radians, areas are areas on the earth, and longitude 180
and the poles are places like any other.

The unit vectors are those of the layouts, with the sine of the latitude as third component, as the tiles and symbols
are placed and drawn. The map has the authalic latitude there, so that its areas are those on the earth: the areas come
from the map.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import shapely
from numba import njit
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..._map import SPHERE, Map, read, sphere, view
from ...geo_utils.plane import RADIUS
from ...geo_utils.sphere import _unit_vectors

__all__ = [
    "SphereShape",
    "azimuthal",
    "bordering_pairs",
    "lonlat",
    "near_pairs",
    "read_shapes",
    "shapes_of",
    "touching_labels",
]

# Angle within which a point lies on an edge: regions that close touch (about 1 m).
_TOUCH = 1.5e-7
# Spacing of the outline samples that measure borders, as a share of the mean region diameter.
_BORDER_SPACING = 0.0025
# Edges searched for nearby points at a time.
_BLOCK = 2000


def lonlat(vectors: NDArray) -> NDArray:
    """Longitude and latitude in degrees of unit vectors."""
    x, y, z = np.atleast_2d(np.asarray(vectors, dtype=float)).T
    return np.column_stack([np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))])


def azimuthal(center: NDArray, vectors: NDArray) -> NDArray:
    """Coordinates of unit *vectors* in the Lambert azimuthal equal-area projection centered on the unit vector *center*."""
    east, north = _basis(center)
    k = np.sqrt(2.0 / np.maximum(1.0 + np.clip(vectors @ center, -1.0, 1.0), 1e-9))
    return np.column_stack([k * (vectors @ east), k * (vectors @ north)])


def _basis(center: NDArray) -> tuple[NDArray, NDArray]:
    east = np.cross([0.0, 0.0, 1.0], center)
    east = east / norm if (norm := np.linalg.norm(east)) > 1e-9 else np.array([1.0, 0.0, 0.0])
    return east, np.cross(center, east)


def _unit(v: NDArray) -> NDArray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _angles(a: NDArray, b: NDArray) -> NDArray:
    return 2.0 * np.arctan2(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))


def _chord(angle: float) -> float:
    return 2.0 * math.sin(min(angle, math.pi) / 2.0)


@njit(cache=True)
def _crossings(points, start, end):
    """Whether each point has an odd number of edges above it on its meridian; all in longitude and ``(x, y, z)``."""
    out = np.zeros(len(points), dtype=np.bool_)
    lon_a = np.arctan2(start[:, 1], start[:, 0])
    lon_b = np.arctan2(end[:, 1], end[:, 0])
    for i in range(len(points)):
        x, y, z = points[i]
        lon = math.atan2(y, x)
        lat = math.asin(min(1.0, max(-1.0, z)))
        odd = False
        for k in range(len(start)):
            da = (lon_a[k] - lon + math.pi) % (2.0 * math.pi) - math.pi
            db = (lon_b[k] - lon + math.pi) % (2.0 * math.pi) - math.pi
            if (da < 0.0) == (db < 0.0) or abs(da - db) >= math.pi:
                continue
            a, b = start[k], end[k]
            nx = a[1] * b[2] - a[2] * b[1]
            ny = a[2] * b[0] - a[0] * b[2]
            nz = a[0] * b[1] - a[1] * b[0]
            if nz == 0.0:
                continue
            if math.atan(-(nx * math.cos(lon) + ny * math.sin(lon)) / nz) > lat:
                odd = not odd
        out[i] = odd
    return out


class SphereShape:
    """Polygons on the sphere, each given by its rings with the region on their left.

    Parameters
    ----------
    polygons : list of (rings, area)
        The rings of a polygon as arrays ``(k, 3)`` of unit vectors, without a repeated end point, and its area in
        steradians.
    """

    def __init__(self, polygons: list[tuple[list[NDArray], float]]) -> None:
        self.polygons = polygons

    @classmethod
    def union(cls, shapes: Sequence[SphereShape]) -> SphereShape:
        """The shapes together."""
        return cls([p for s in shapes for p in s.polygons])

    # -- the part of the shapely interface that the tile layout uses on both surfaces --------------------------

    @property
    def is_empty(self) -> bool:
        return not self.polygons

    @property
    def area(self) -> float:
        """Area in square meters."""
        return RADIUS**2 * sum(a for _, a in self.polygons)

    @property
    def centroid(self) -> shapely.Point:
        """The middle of the shape in longitude and latitude."""
        return shapely.Point(lonlat(self.center)[0])

    @property
    def geoms(self) -> list[SphereShape]:
        """The connected parts: polygons that share an edge are one part."""
        ids: dict[bytes, int] = {}
        owner, key = [], []
        for p, (rings, _) in enumerate(self.polygons):
            for ring in rings:
                for a, b in zip(ring, np.roll(ring, -1, axis=0), strict=True):
                    x, y = a.tobytes(), b.tobytes()
                    key.append(ids.setdefault(min(x, y) + max(x, y), len(ids)))
                    owner.append(p)
        n = len(self.polygons)
        incidence = csr_array((np.ones(len(key)), (owner, key)), shape=(n, len(ids)))
        labels = connected_components(incidence @ incidence.T, directed=False)[1]
        return [SphereShape([self.polygons[p] for p in np.flatnonzero(labels == k)]) for k in range(labels.max() + 1)]

    # -- outline ----------------------------------------------------------------------------------------------

    @functools.cached_property
    def edges(self) -> tuple[NDArray, NDArray]:
        """Start and end of the edges of the outline: borders between polygons of the shape are not part of it."""
        rings = [r for rings, _ in self.polygons for r in rings]
        if not rings:
            return np.zeros((0, 3)), np.zeros((0, 3))
        start = np.vstack(rings)
        end = np.vstack([np.roll(r, -1, axis=0) for r in rings])
        if len(self.polygons) > 1:
            forward = [a.tobytes() + b.tobytes() for a, b in zip(start, end, strict=True)]
            backward = {b.tobytes() + a.tobytes() for a, b in zip(start, end, strict=True)}
            keep = np.array([key not in backward for key in forward])
            start, end = start[keep], end[keep]
        return start, end

    @property
    def length(self) -> float:
        """Length of the outline in radians."""
        return float(_angles(*self.edges).sum())

    def samples(self, spacing: float) -> tuple[NDArray, NDArray]:
        """Points along the outline, at most *spacing* apart, and the length of outline that each stands for."""
        start, end = self.edges
        length = _angles(start, end)
        pieces = np.maximum(np.ceil(length / spacing), 1).astype(np.int64)
        edge = np.repeat(np.arange(len(start)), pieces)
        t = (np.arange(pieces.sum()) - np.repeat(np.cumsum(pieces) - pieces, pieces) + 0.5) / pieces[edge]
        points = _unit(start[edge] + t[:, None] * (end[edge] - start[edge]))
        return points, length[edge] / pieces[edge]

    def points_at(self, fractions: NDArray) -> NDArray | None:
        """The points at *fractions* of the length of the outline, or None without one."""
        start, end = self.edges
        length = _angles(start, end)
        along = np.r_[0.0, np.cumsum(length)]
        if along[-1] <= 0:
            return None
        at = fractions * along[-1]
        i = np.clip(np.searchsorted(along, at, side="right") - 1, 0, len(length) - 1)
        t = (at - along[i]) / np.where(length[i] > 0, length[i], 1.0)
        return _unit(start[i] + t[:, None] * (end[i] - start[i]))

    # -- position ---------------------------------------------------------------------------------------------

    @functools.cached_property
    def center(self) -> NDArray:
        """The centroid: that of the area in the equal-area projection centered on the shape."""
        start, end = self.edges
        if not len(start):
            return np.array([1.0, 0.0, 0.0])
        length = _angles(start, end)
        weights = length if length.sum() > 0 else np.ones(len(length))
        mean = (weights[:, None] * (start + end)).sum(axis=0)
        middle = mean / norm if (norm := np.linalg.norm(mean)) > 1e-9 else start[0]
        a, b = azimuthal(middle, start), azimuthal(middle, end)
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        area = cross.sum() / 2.0
        if abs(area) < 1e-14:
            return _unit(middle)
        x, y = ((a + b) * cross[:, None]).sum(axis=0) / (6.0 * area)
        distance = math.hypot(x, y)
        if distance == 0:
            return middle
        arc = 2.0 * math.asin(min(distance / 2.0, 1.0))
        east, north = _basis(middle)
        return math.cos(arc) * middle + math.sin(arc) * (x * east + y * north) / distance

    def contains(self, vectors: NDArray) -> NDArray[np.bool_]:
        """Which of the unit *vectors* lie inside one of the polygons."""
        inside = np.zeros(len(vectors), dtype=bool)
        for center, radius, frame, start, end, around in self._tests:
            near = np.flatnonzero(~inside & (vectors @ center >= math.cos(radius) - 1e-12))
            if len(near):
                inside[near] = _crossings(np.ascontiguousarray(vectors[near] @ frame.T), start, end) ^ around
        return inside

    @functools.cached_property
    def _tests(self) -> list[tuple]:
        """For every polygon: center and radius of a cap that holds it, and its edges in a frame with the center on
        the equator, with whether the north pole of that frame is inside.
        """
        tests = []
        for rings, area in self.polygons:
            if area <= 0:
                continue
            start = np.vstack(rings)
            end = np.vstack([np.roll(r, -1, axis=0) for r in rings])
            center = _unit(start.sum(axis=0)) if np.linalg.norm(start.sum(axis=0)) > 1e-6 else start[0]
            radius = float(_angles(start, center).max())
            if radius >= math.pi / 2:  # a polygon of more than a hemisphere is not held by a cap around its vertices
                radius = math.pi
            frame = np.vstack([center, *_basis(center)])
            a, b = np.ascontiguousarray(start @ frame.T), np.ascontiguousarray(end @ frame.T)
            turn = np.arctan2(b[:, 1], b[:, 0]) - np.arctan2(a[:, 1], a[:, 0])
            around = float(((turn + math.pi) % (2.0 * math.pi) - math.pi).sum()) > math.pi
            tests.append((center, radius, frame, a, b, around))
        return tests

    # -- shape ------------------------------------------------------------------------------------------------

    def local(self) -> Any:
        """The shape as polygons of the plane: the equal-area projection of the unit sphere centered on it."""
        center = self.center
        outers: list[Any] = []
        holes: list[Any] = []
        for rings, _ in self.polygons:
            for ring in rings:
                if len(ring) < 3:
                    continue
                polygon = shapely.make_valid(shapely.Polygon(azimuthal(center, ring)))
                (outers if shapely.is_ccw(shapely.LinearRing(azimuthal(center, ring))) else holes).append(polygon)
        return shapely.difference(shapely.union_all(outers), shapely.union_all(holes))


def shapes_of(map_: Map, ring_areas: NDArray | None = None) -> list[SphereShape]:
    """One shape per region of a map of the sphere; *ring_areas* are followed areas of its rings, if known."""
    if ring_areas is None:
        ring_areas = sphere.ring_areas(map_.points, map_.ring_vertices, map_.ring_offsets)[0]
    n = len(map_.polygon_region)
    areas = np.bincount(map_.ring_polygon, ring_areas, n)
    areas = np.where(np.abs(areas) < 1e-15, 0.0, np.mod(areas, 4.0 * np.pi))
    at = sphere.to_lonlat(map_.points)
    points = _unit_vectors(at[:, 0], at[:, 1])
    rings: list[list[NDArray]] = [[] for _ in range(n)]
    for r, p in enumerate(map_.ring_polygon):
        rings[p].append(points[map_.ring_vertices[map_.ring_offsets[r] : map_.ring_offsets[r + 1]]])
    polygons: list[list] = [[] for _ in range(map_.n_regions)]
    for p, region in enumerate(map_.polygon_region):
        polygons[region].append((rings[p], float(areas[p])))
    for region in np.flatnonzero(map_.everywhere):
        polygons[region] = [([], 4.0 * np.pi)]
    return [SphereShape(p) for p in polygons]


def read_shapes(gdf: Any) -> tuple[list[SphereShape], NDArray[np.object_]]:
    """The regions of *gdf* as shapes of the sphere, and as polygons in longitude and latitude."""
    map_ = read(gdf, SPHERE)
    return shapes_of(map_), view(map_)


def _owned_samples(shapes: Sequence[SphereShape], spacing: float) -> tuple[NDArray, NDArray, NDArray]:
    found = [s.samples(spacing) for s in shapes]
    points = np.vstack([p for p, _ in found])
    weights = np.concatenate([w for _, w in found])
    return points, weights, np.repeat(np.arange(len(shapes)), [len(w) for _, w in found])


def near_pairs(shapes: Sequence[SphereShape], distance: float, spacing: float) -> tuple[NDArray, NDArray]:
    """Pairs of shapes, as two arrays of indices in both orders, with outlines less than *distance* radians apart."""
    points, _, owner = _owned_samples(shapes, spacing)
    near = np.zeros((len(shapes),) * 2, dtype=bool)
    reach = _chord(distance)
    # one shape at a time: a list of all close pairs of points takes much memory
    for i in range(len(shapes) - 1):
        mine, later = points[owner == i], owner > i
        if not len(mine) or not later.any():
            continue
        distances, _ = cKDTree(mine).query(points[later], distance_upper_bound=np.nextafter(reach, np.inf))
        near[i, owner[later][np.isfinite(distances)]] = True
    first, second = np.nonzero(near | near.T)
    return first, second


def _on_edges(points: NDArray, start: NDArray, end: NDArray, distance: float) -> tuple[NDArray, NDArray]:
    """Pairs of a point and an edge, as two arrays of indices, at most *distance* radians apart."""
    tree = cKDTree(points)
    middle = 0.5 * (start + end)
    reach = 0.5 * np.linalg.norm(end - start, axis=1) + _chord(distance)
    found: list[tuple[NDArray, NDArray]] = [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))]
    for first in range(0, len(start), _BLOCK):  # in blocks: all candidate pairs at once take much memory
        near = tree.query_ball_point(middle[first : first + _BLOCK], reach[first : first + _BLOCK])
        edge = first + np.repeat(np.arange(len(near)), [len(x) for x in near])
        point = np.fromiter((i for x in near for i in x), np.int64, len(edge))
        a, d, p = start[edge], end[edge] - start[edge], points[point]
        t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0.0, 1.0)
        on = _angles(_unit(a + t[:, None] * d), p) <= distance
        found.append((point[on], edge[on]))
    return np.concatenate([p for p, _ in found]), np.concatenate([e for _, e in found])


def _owned_edges(shapes: Sequence[SphereShape]) -> tuple[NDArray, NDArray, NDArray]:
    edges = [s.edges for s in shapes]
    start = np.vstack([a for a, _ in edges])
    end = np.vstack([b for _, b in edges])
    return start, end, np.repeat(np.arange(len(shapes)), [len(a) for a, _ in edges])


def bordering_pairs(
    shapes: Sequence[SphereShape], distance_tolerance: float | None = None
) -> list[tuple[int, int, float]]:
    """Neighbor pairs on the sphere, by the rule of the plane (see ``find_neighbor_pairs``).

    Two regions are neighbors when their outlines run alongside each other, within *distance_tolerance* meters (default:
    1 % of the mean region diameter), for more than 5 % of the mean region diameter. Returns ``(i, j, length)`` with
    ``i < j`` and the length in meters.
    """
    n = len(shapes)
    if n < 2:
        return []
    diameter = 2.0 * math.sqrt(sum(s.area for s in shapes) / n / math.pi) / RADIUS
    width = 0.01 * diameter if distance_tolerance is None else distance_tolerance / RADIUS
    if width <= 0:
        return []
    points, weights, owner = _owned_samples(shapes, _BORDER_SPACING * diameter)
    start, end, edge_owner = _owned_edges(shapes)
    point, edge = _on_edges(points, start, end, max(width, _TOUCH))
    other = edge_owner[edge]
    keep = owner[point] != other
    # every sample counts once for every other region that it runs alongside
    found = np.unique(point[keep] * n + other[keep])
    point, other = found // n, found % n
    along = coo_matrix((weights[point], (owner[point], other)), shape=(n, n)).tocsr()
    shared = 0.5 * (along + along.T).toarray()
    i, j = np.nonzero(np.triu(shared > 0.05 * diameter, 1))
    return [(int(a), int(b), float(shared[a, b] * RADIUS)) for a, b in zip(i, j, strict=True)]


def touching_labels(shapes: Sequence[SphereShape]) -> NDArray[np.intp]:
    """Land mass of each shape: shapes with a vertex on an edge of the other are one."""
    n = len(shapes)
    start, end, owner = _owned_edges(shapes)
    vertex, edge = _on_edges(start, start, end, _TOUCH)
    graph = coo_matrix((np.ones(len(vertex)), (owner[vertex], owner[edge])), shape=(n, n))
    return np.asarray(connected_components(graph, directed=False)[1], dtype=np.intp)
