"""Polygons to a map: neighbors on the same points, cuts at longitude 180 and at the poles joined, long edges split."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import plane, sphere
from .layout import Layout
from .map import Map

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = ["SPHERE", "read", "read_polygons"]

#: Compute on the sphere.
SPHERE = "sphere"

# Longest edge in meters of longitude and latitude input computed on the sphere, without added points.
_SPHERE_SPACING = float(np.radians(1.0) * sphere.RADIUS)
# Spacing in meters of the points that carry the shape of an edge into other coordinates.
_SPACING = 25_000.0
# Degrees within which a longitude is 180 or a latitude is a pole.
_ON_CUT = 1e-9
# Distance of unit vectors that are the same point, apart by the rounding of a conversion.
_SAME = 1e-12
#: Halvings of the pieces of an edge that crosses another one, at most: from 25 km to 25 m, from 1 degree to 100 m.
_REFINEMENTS = 10


def read(gdf: gpd.GeoDataFrame, computed: Any = None) -> Map:
    """A map of the polygons of *gdf*, one region per row.

    Parameters
    ----------
    gdf : GeoDataFrame
        Polygons and MultiPolygons.
    computed : {"sphere"}, CRS or None
        Where the map is computed: on the sphere, in the plane of a projection, or (None) in the coordinates as given.

    Returns
    -------
    Map
        Points with identical positions are one point; no other points are merged or moved. Cuts at longitude 180 and
        along the poles are joined; a point that only a cut uses is not part of the map. Points are added, and marked,
        on edges whose shape would otherwise be lost: on the sphere on longitude and latitude edges longer than 1
        degree; every 25 km where longitude and latitude are computed in a projection, along the shortest path; and
        every 25 km where another projection is computed on the sphere or in a different projection, along the straight
        line of the input. A map is drawn with straight segments between its points, on the sphere in the
        equal-area cylindrical plane. Where two edges of a region that is valid in *gdf* would cross there, more points
        are added on them, on the same paths, until they do not. Edges that still cross after that, as where their paths
        cross each other, keep the points they had, and the region is listed in :attr:`Map.tangled`.

    Raises
    ------
    ValueError
        For input without a coordinate system that needs one, rows without a polygon, coordinates that are not finite,
        and longitude and latitude edges that span more than 180 degrees of longitude.
    """
    geometries = np.asarray(gdf.geometry.values, dtype=object)
    _check_polygons(geometries, gdf.index)
    on_sphere = isinstance(computed, str) and computed == SPHERE
    target = None if computed is None or on_sphere else pyproj.CRS.from_user_input(computed)
    source = None if gdf.crs is None else pyproj.CRS.from_user_input(gdf.crs)
    if source is None and (on_sphere or target is not None):
        raise ValueError("the input needs a coordinate system")
    # input computed as given has no position on the earth to compare: its points are those of its coordinates
    on_earth = source is not None and (on_sphere or (target is not None and target != source))
    geographic = source is not None and source.is_geographic

    xy, ring_offsets, ring_polygon, polygon_region = _rings(shapely.orient_polygons(geometries))
    halves: NDArray[np.int64] = np.zeros(0, dtype=np.int64)
    before: NDArray[np.int64] = halves
    after: NDArray[np.int64] = halves
    lonlat = None
    if source is not None and on_earth:
        if geographic:
            _check_span(xy, ring_offsets, ring_polygon, polygon_region, gdf.index)
            xy, ring_offsets, halves = _split_antipodal(xy, ring_offsets)
            before, after = halves - 1, plane.following(ring_offsets)[halves]
        lonlat = _lonlat(xy, source)
        vertex, first = _identical(sphere.from_lonlat(lonlat))
        on_meridian = np.abs(lonlat[first, 0]) >= 180.0 - _ON_CUT
        on_pole = np.abs(lonlat[first, 1]) >= 90.0 - _ON_CUT
    else:
        _, first, vertex = np.unique(xy, axis=0, return_index=True, return_inverse=True)
        vertex = vertex.ravel()
        on_meridian = on_pole = np.zeros(len(first), dtype=bool)
    file_xy = xy[first]

    given_next = plane.following(ring_offsets)
    ring_vertices, ring_offsets, corner = _without_repeats(vertex, ring_offsets)
    # projected input on the earth: a point can have several positions in it, as on the two sides of longitude 180,
    # so the straight lines of its edges are those the rings give, not those between the positions kept for the points
    keys: NDArray = np.zeros(0, dtype=np.int64)
    lines: NDArray = np.zeros((2, 0, 2))
    if on_earth and not geographic:
        keys, lines = _lines(ring_vertices, ring_offsets, xy[corner], xy[given_next[corner]], len(first))
    # the cuts: edges along longitude 180 or a pole that a region walks in both directions
    ends = ring_vertices[plane.following(ring_offsets)]
    cut = on_meridian | on_pole
    ring_vertices, ring_offsets, ring_polygon, polygon_region, everywhere = _join_cuts(
        ring_vertices,
        ring_offsets,
        ring_polygon,
        polygon_region,
        np.flatnonzero((ring_vertices != ends) & cut[ring_vertices] & cut[ends]),
        len(geometries),
    )

    n = len(first)
    added_from, added_to = np.full(n, -1), np.full(n, -1)
    added_at = np.zeros(n)
    # the middles of edges between opposite points of the sphere are points added to those edges
    added_from[vertex[halves]], added_to[vertex[halves]] = vertex[before], vertex[after]
    added_at[vertex[halves]] = 0.5

    # points that only a cut used are not points of the map
    used = np.zeros(n, dtype=bool)
    used[ring_vertices] = True
    number = np.where(used, np.cumsum(used) - 1, -1)
    ring_vertices = number[ring_vertices]
    added_from = np.where(added_from >= 0, number[added_from], -1)[used]
    added_to = np.where(added_to >= 0, number[added_to], -1)[used]
    added_at, file_xy = added_at[used], file_xy[used]
    n = len(file_xy)

    if lonlat is not None and on_sphere:
        points = sphere.from_lonlat(lonlat[first][used])
    else:
        points = _project(file_xy, source, target)

    tangled: NDArray = np.zeros(0, dtype=np.int64)
    if source is not None and on_earth:
        a, b, edge_of = _split_edges(ring_vertices, ring_offsets)
        if geographic:
            spacing = _SPHERE_SPACING if on_sphere else _SPACING
            ends = sphere.from_lonlat(file_xy)
            length = sphere.length(ends[a], ends[b])
        else:
            spacing = _SPACING
            point = np.flatnonzero(used)
            line_a, line_b = lines[:, np.searchsorted(keys, point[a] * len(used) + point[b])]
            length = plane.length(line_a, line_b) * source.axis_info[0].unit_conversion_factor
        pieces = np.maximum(np.ceil(length / spacing - 1e-9), 1).astype(np.int64)

        def between(edges: NDArray, pieces: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
            """The points that cut each of the *edges* into *pieces*: their start per edge, edge, fraction, position."""
            start = np.concatenate([[0], np.cumsum(pieces - 1)])
            edge = np.repeat(np.arange(len(edges)), pieces - 1)
            t = (np.arange(start[-1]) - start[edge] + 1) / pieces[edge]
            edge_of_input = edges[edge]
            if geographic:
                position = sphere.interpolate(ends[a[edge_of_input]], ends[b[edge_of_input]], t)
                if not on_sphere:
                    position = _project(sphere.to_lonlat(position), source.geodetic_crs, target)
            else:
                position = plane.interpolate(line_a[edge_of_input], line_b[edge_of_input], t)
                position = (
                    sphere.from_lonlat(_lonlat(position, source)) if on_sphere else _project(position, source, target)
                )
            return start, edge, t, position

        pieces, tangled = _untangle(
            pieces, between, points, a, b, edge_of, ring_offsets, ring_polygon, polygon_region, geometries
        )
        start, edge, t, position = between(np.arange(len(a)), pieces)
        points = np.vstack([points, position])
        added_from = np.concatenate([added_from, a[edge]])
        added_to = np.concatenate([added_to, b[edge]])
        added_at = np.concatenate([added_at, t])
        ring_vertices, ring_offsets = _insert(ring_vertices, ring_offsets, edge_of, n, start)

    if not np.isfinite(points).all():
        raise ValueError("the input reaches beyond the area that the projection covers")
    return Map(
        surface=sphere if on_sphere else plane,
        points=points,
        ring_vertices=ring_vertices,
        ring_offsets=ring_offsets,
        ring_polygon=ring_polygon,
        polygon_region=polygon_region,
        n_regions=len(geometries),
        added_from=added_from,
        added_to=added_to,
        added_at=added_at,
        everywhere=everywhere,
        tangled=tangled,
    )


def _untangle(
    pieces: NDArray,
    between: Callable[[NDArray, NDArray], tuple[NDArray, NDArray, NDArray, NDArray]],
    points: NDArray,
    a: NDArray,
    b: NDArray,
    edge_of: NDArray,
    offsets: NDArray,
    ring_polygon: NDArray,
    polygon_region: NDArray,
    geometries: NDArray,
) -> tuple[NDArray, NDArray]:
    """The number of pieces of every edge at which no two edges of a valid region cross as straight segments, and the
    regions whose edges cross with any number of them, which keep the pieces given.

    *between* gives the points that cut edges into pieces, and *points* the ends of the edges ``a -> b``. Both are on
    the sphere (unit vectors), where the segments are those of the equal-area cylindrical plane, or in the plane.
    """
    region = polygon_region[ring_polygon[np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))]]
    regions: list[set[int]] = [set() for _ in range(len(a))]
    for e, r in zip(edge_of.tolist(), region.tolist(), strict=True):
        if e >= 0:
            regions[e].add(r)
    given = pieces
    valid: dict[int, bool] = {}
    changed: NDArray = np.arange(len(a))
    inner: list[NDArray] = [np.empty((0, points.shape[1]))] * len(a)
    for refinement in range(_REFINEMENTS + 1):
        start, _, _, position = between(changed, pieces[changed])
        for k, e in enumerate(changed.tolist()):
            inner[e] = position[start[k] : start[k + 1]]
        first = np.concatenate([[0], np.cumsum(pieces)])
        of_edge = np.repeat(np.arange(len(a)), pieces)
        begin, end = np.empty((first[-1], points.shape[1])), np.empty((first[-1], points.shape[1]))
        begin[first[:-1]], end[first[1:] - 1] = points[a], points[b]
        interior = np.ones(first[-1], dtype=bool)
        interior[first[:-1]] = False
        # a map without borders has no edges at all
        points_between = np.concatenate([np.empty((0, points.shape[1])), *inner])
        begin[interior] = points_between
        interior = np.ones(first[-1], dtype=bool)
        interior[first[1:] - 1] = False
        end[interior] = points_between

        pairs = of_edge[_crossing_segments(begin, end)]
        tangled: set[int] = set()
        crossed: set[int] = set()
        for one, other in pairs.tolist():
            for r in regions[one] & regions[other]:
                if r not in valid:
                    valid[r] = bool(shapely.is_valid(geometries[r]))
                if valid[r]:
                    tangled.update((one, other))
                    crossed.add(r)
        if not tangled:
            return pieces, np.zeros(0, dtype=np.int64)
        changed = np.array(sorted(tangled))
        if refinement < _REFINEMENTS:
            pieces = pieces.copy()
            pieces[changed] *= 2
    # no number of points resolves these edges: they stay as they were
    pieces = pieces.copy()
    pieces[changed] = given[changed]
    return pieces, np.array(sorted(crossed), dtype=np.int64)


def _crossing_segments(begin: NDArray, end: NDArray) -> NDArray:
    """Pairs ``(k, 2)`` of the segments ``begin -> end`` that cross each other in the plane they are drawn in.

    Unit vectors are drawn by longitude and the sine of the latitude, each segment the short way around. Segments that
    end on a pole are left out.
    """
    if begin.shape[1] == 3:
        keep = np.flatnonzero((np.abs(begin[:, 2]) < 1.0 - _SAME) & (np.abs(end[:, 2]) < 1.0 - _SAME))
        x0 = np.arctan2(begin[keep, 1], begin[keep, 0])
        x1 = np.arctan2(end[keep, 1], end[keep, 0])
        turn = 2.0 * np.pi
        x1 = x1 + turn * np.round((x0 - x1) / turn)
        u, v = np.column_stack([x0, begin[keep, 2]]), np.column_stack([x1, end[keep, 2]])
        # a segment across longitude 180 is drawn on both sides of it
        over = np.flatnonzero(np.abs(x1) > np.pi)
        shift = np.column_stack([-turn * np.sign(x1[over]), np.zeros(len(over))])
        u, v = np.vstack([u, u[over] + shift]), np.vstack([v, v[over] + shift])
        keep = np.concatenate([keep, keep[over]])
    else:
        keep, u, v = np.arange(len(begin)), begin, end
    n = len(u)
    pairs = plane.crossing_edges(np.vstack([u, v]), np.arange(n), np.arange(n, 2 * n))
    return keep[pairs]


def read_polygons(geometries: Any) -> Map:
    """A map of polygons in the plane of their own coordinates, one region per geometry, with their layout.

    Parameters
    ----------
    geometries : sequence of Polygon or MultiPolygon

    Returns
    -------
    Map
        Points with identical positions are one point; no other points are merged or moved, and none are added.
        :attr:`Map.layout` keeps the order of the vertices, so that the polygons of a state have the vertices of
        the input.

    Raises
    ------
    ValueError
        For a geometry that is not a Polygon or MultiPolygon.
    """
    geometries = np.asarray(list(geometries), dtype=object)
    kind = shapely.get_type_id(geometries)
    if not np.isin(kind, [3, 6]).all():
        if (kind == 0).any():
            raise ValueError(
                "Point geometries are not supported as cartogram input; this operation requires polygon "
                "geometries. Convert point features to small polygons (e.g. by buffering) before passing them in."
            )
        raise ValueError("invalid input: this operation requires Polygon and MultiPolygon geometries")
    geometry_type, xy, offsets = shapely.to_ragged_array(geometries, include_z=False)
    if geometry_type == shapely.GeometryType.POLYGON:
        offsets = (*offsets, np.arange(len(geometries) + 1))
    ring_offsets, polygon_offsets, region_offsets = (np.asarray(o, dtype=np.int64) for o in offsets)

    points, vertex = np.unique(xy, axis=0, return_inverse=True)
    n_rings = len(ring_offsets) - 1
    # the outline of a polygon is counter-clockwise in a map, a hole clockwise
    area = plane.ring_areas(xy, np.arange(len(xy)), ring_offsets)[0]
    outline = np.zeros(n_rings, dtype=bool)
    outline[polygon_offsets[:-1][np.diff(polygon_offsets) > 0]] = True
    layout = Layout(
        vertex=vertex.ravel().astype(np.int64),
        ring_offsets=ring_offsets,
        polygon_offsets=polygon_offsets,
        region_offsets=region_offsets,
        single=kind == 3,
        reversed_rings=np.where(outline, area < 0, area > 0),
    )
    ring_vertices, map_offsets = layout.rings()
    n = len(points)
    return Map(
        surface=plane,
        points=points,
        ring_vertices=ring_vertices,
        ring_offsets=map_offsets,
        ring_polygon=layout.ring_polygon,
        polygon_region=layout.polygon_region,
        n_regions=len(geometries),
        added_from=np.full(n, -1),
        added_to=np.full(n, -1),
        added_at=np.zeros(n),
        everywhere=np.zeros(len(geometries), dtype=bool),
        layout=layout,
    )


def _check_polygons(geometries: NDArray, index: Any) -> None:
    present = ~(shapely.is_missing(geometries) | shapely.is_empty(geometries))
    bad = ~present | ~np.isin(shapely.get_type_id(geometries), [3, 6])
    if bad.any():
        raise ValueError(f"invalid input: rows {index[bad].tolist()[:10]!r} have no polygon")


def _rings(geometries: NDArray) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Coordinates of the rings without their repeated end point, ring offsets, polygons and regions."""
    polygons, region = shapely.get_parts(geometries, return_index=True)
    rings, polygon = shapely.get_rings(polygons, return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    if not np.isfinite(xy).all():
        raise ValueError("invalid input: coordinates that are not finite")
    count = np.bincount(ring, minlength=len(rings))
    keep = np.ones(len(xy), dtype=bool)
    keep[np.cumsum(count) - 1] = False
    offsets = np.concatenate([[0], np.cumsum(count - 1)]).astype(np.int64)
    return xy[keep], offsets, polygon.astype(np.int64), region.astype(np.int64)


def _check_span(xy: NDArray, offsets: NDArray, ring_polygon: NDArray, polygon_region: NDArray, index: Any) -> None:
    following = plane.following(offsets)
    jump = np.abs(xy[following, 0] - xy[:, 0]) > 180.0
    jump &= ~((np.abs(xy[:, 1]) >= 90.0 - _ON_CUT) & (np.abs(xy[following, 1]) >= 90.0 - _ON_CUT))
    if jump.any():
        ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        rows = index[np.unique(polygon_region[ring_polygon[ring[jump]]])].tolist()
        raise ValueError(
            f"rows {rows[:10]!r} have edges that span more than 180 degrees of longitude. Split polygons at "
            "longitude 180, and close a polygon around a pole along the antimeridian and the pole."
        )


def _split_antipodal(xy: NDArray, offsets: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """A point in the middle of every edge that joins opposite points of the earth, as from pole to pole.

    Such points have no shortest path; the input says which one is meant. Returns the coordinates, the ring offsets and
    the positions of the added points.
    """
    b = xy[plane.following(offsets)]
    pole = (np.abs(xy[:, 1]) >= 90.0 - _ON_CUT) & (np.abs(b[:, 1]) >= 90.0 - _ON_CUT) & (xy[:, 1] * b[:, 1] < 0)
    equator = (np.abs(xy[:, 1] + b[:, 1]) < _ON_CUT) & (np.abs(np.abs(b[:, 0] - xy[:, 0]) - 180.0) < _ON_CUT)
    split = np.flatnonzero(pole | equator)
    if not len(split):
        return xy, offsets, split
    out = np.insert(xy, split + 1, 0.5 * (xy[split] + b[split]), axis=0)
    return out, offsets + np.searchsorted(split, offsets), split + 1 + np.arange(len(split))


def _lonlat(xy: NDArray, source: pyproj.CRS) -> NDArray:
    """Longitudes in (-180, 180] and latitudes; points on longitude 180 or a pole have one form."""
    if source.is_geographic:
        lonlat = np.array(xy, dtype=float)
    else:
        inverse = pyproj.Transformer.from_crs(source, source.geodetic_crs, always_xy=True)
        # pyproj converts a single point through a scalar
        lonlat = np.column_stack(inverse.transform(*np.resize(xy, (max(len(xy), 2), 2)).T))[: len(xy)]
        if not np.isfinite(lonlat).all():
            raise ValueError("the input has vertices outside the area that its projection covers")
    outside = np.abs(lonlat[:, 0]) > 180.0
    lonlat[outside, 0] = (lonlat[outside, 0] + 180.0) % 360.0 - 180.0
    lonlat[np.abs(lonlat[:, 0]) >= 180.0 - _ON_CUT, 0] = 180.0
    pole = np.abs(lonlat[:, 1]) >= 90.0 - _ON_CUT
    lonlat[pole, 1] = np.sign(lonlat[pole, 1]) * 90.0
    return lonlat


def _project(xy: NDArray, source: pyproj.CRS | None, target: pyproj.CRS | None) -> NDArray:
    if target is None or source is None or source == target or not len(xy):
        return np.array(xy, dtype=float)
    forward = pyproj.Transformer.from_crs(source, target, always_xy=True)
    return np.column_stack(forward.transform(*np.resize(xy, (max(len(xy), 2), 2)).T))[: len(xy)]


def _identical(unit: NDArray) -> tuple[NDArray, NDArray]:
    """The point of every vertex, and the first vertex of every point, points numbered by first appearance."""
    n = len(unit)
    pairs = cKDTree(unit).query_pairs(_SAME, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    label = connected_components(graph, directed=False)[1]
    _, first = np.unique(label, return_index=True)
    order = np.argsort(first)
    number = np.empty(len(first), dtype=np.int64)
    number[order] = np.arange(len(first))
    return number[label], first[order]


def _without_repeats(vertex: NDArray, offsets: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """The rings without points that repeat the one before; a ring keeps at least one point.

    Also returns the position in *vertex* of every point kept: that of the last vertex of its run of repeats.
    """
    keep = vertex[plane.following(offsets)] != vertex
    ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    empty = np.bincount(ring[keep], minlength=len(offsets) - 1) == 0
    keep[offsets[:-1][empty]] = True
    count = np.bincount(ring[keep], minlength=len(offsets) - 1)
    offsets = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
    return vertex[keep].astype(np.int64), offsets, np.flatnonzero(keep)


def _lines(vertices: NDArray, offsets: NDArray, start: NDArray, end: NDArray, n_points: int) -> tuple[NDArray, NDArray]:
    """The straight line of every distinct edge, as the first ring that walks it gives it.

    *start* and *end* are the positions at the two ends of the edge that starts at every vertex of the rings. Returns
    the sorted keys ``a * n_points + b`` of the edges with ``a < b``, and the positions of ``a`` and of ``b``.
    """
    other = vertices[plane.following(offsets)]
    keys, first = np.unique(np.minimum(vertices, other) * n_points + np.maximum(vertices, other), return_index=True)
    line = np.stack([start[first], end[first]])
    backwards = vertices[first] > other[first]
    line[:, backwards] = line[::-1, backwards]
    return keys, line


def _join_cuts(
    vertices: NDArray,
    offsets: NDArray,
    ring_polygon: NDArray,
    polygon_region: NDArray,
    candidates: NDArray,
    n_regions: int,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Remove those of the edges *candidates* that a region walks in both directions, and relink its rings."""
    everywhere = np.zeros(n_regions, dtype=bool)
    following = plane.following(offsets)
    a, b = vertices, vertices[following]
    ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    region = polygon_region[ring_polygon[ring]]
    waiting: dict[tuple[int, int, int], list[int]] = {}
    twin = np.full(len(vertices), -1)
    for e in candidates.tolist():
        other = waiting.get((int(region[e]), int(b[e]), int(a[e])))
        if other:
            partner = other.pop()
            twin[e], twin[partner] = partner, e
        else:
            waiting.setdefault((int(region[e]), int(a[e]), int(b[e])), []).append(e)
    joined = np.flatnonzero(twin >= 0)
    if not len(joined):
        return vertices, offsets, ring_polygon, polygon_region, everywhere

    # polygons joined by a cut are one polygon
    n = len(polygon_region)
    graph = coo_matrix(
        (np.ones(len(joined)), (ring_polygon[ring[joined]], ring_polygon[ring[twin[joined]]])), shape=(n, n)
    )
    label = connected_components(graph, directed=False)[1]
    _, first_polygon, polygon_of = np.unique(label, return_index=True, return_inverse=True)

    # an edge is followed by the next one of its ring; a removed edge by the one after its twin
    visited = twin >= 0
    cut_ring = np.bincount(ring[joined], minlength=len(offsets) - 1) > 0
    out: list[NDArray] = []
    owner: list[int] = []
    for r in range(len(offsets) - 1):
        start, end = offsets[r], offsets[r + 1]
        if not cut_ring[r]:
            if not visited[start:end].all():
                visited[start:end] = True
                out.append(vertices[start:end])
                owner.append(int(polygon_of[ring_polygon[r]]))
            continue
        for e0 in range(start, end):
            if visited[e0]:
                continue
            walk, e = [], e0
            while not visited[e]:
                visited[e] = True
                walk.append(int(vertices[e]))
                e = int(following[e])
                while twin[e] >= 0:
                    e = int(following[twin[e]])
            out.append(np.asarray(walk, dtype=np.int64))
            owner.append(int(polygon_of[ring_polygon[r]]))
    new_region = polygon_region[first_polygon]
    # a region whose edges were all cuts has no border: it covers the whole sphere
    everywhere[np.unique(region[joined])] = True
    everywhere[new_region[np.asarray(owner, dtype=np.int64)]] = False
    count = [len(part) for part in out]
    return (
        np.concatenate(out) if out else np.zeros(0, dtype=np.int64),
        np.concatenate([[0], np.cumsum(count)]).astype(np.int64),
        np.asarray(owner, dtype=np.int64),
        new_region,
        everywhere,
    )


def _split_edges(vertices: NDArray, offsets: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """The distinct edges ``(a, b)`` with ``a < b``, and for every vertex of the rings the edge that starts there."""
    other = vertices[plane.following(offsets)]
    ends = np.column_stack([np.minimum(vertices, other), np.maximum(vertices, other)])
    unique, edge = np.unique(ends, axis=0, return_inverse=True)
    real = unique[:, 0] != unique[:, 1]
    number = np.where(real, np.cumsum(real) - 1, -1)
    return unique[real, 0], unique[real, 1], number[edge.ravel()]


def _insert(
    vertices: NDArray, offsets: NDArray, edge: NDArray, first_new: int, start: NDArray
) -> tuple[NDArray, NDArray]:
    """The rings with the added points of their edges, in the direction of the ring."""
    count = np.where(edge >= 0, np.append(np.diff(start), 0)[edge], 0)
    position = np.concatenate([[0], np.cumsum(count + 1)])
    out = np.empty(position[-1], dtype=np.int64)
    out[position[:-1]] = vertices
    source = np.repeat(np.arange(len(vertices)), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    forward = vertices[source] < vertices[plane.following(offsets)][source]
    out[position[source] + 1 + k] = first_new + start[edge[source]] + np.where(forward, k, count[source] - 1 - k)
    return out, position[offsets]
