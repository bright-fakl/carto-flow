"""Make neighbors whose borders differ by less than a tolerance share them."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon

from .validity import repair_polygons

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = ["join_borders"]

_Input = TypeVar("_Input", "gpd.GeoDataFrame", "gpd.GeoSeries")


def join_borders(geometries: _Input, tolerance: float) -> _Input:
    """Make neighbors whose borders differ by less than *tolerance* share them.

    Neighboring polygons often store their common border twice, with points that differ slightly, which leaves narrow
    gaps and overlaps. Where two such copies are within *tolerance* of each other, their near points become one point,
    halfway between them, and a point of one copy that lies on an edge of the other is inserted into that edge. Every
    row is one region.

    The coordinate system of the input decides where this is computed, and with it the unit of *tolerance*:

    - Longitude and latitude (a geographic coordinate system): on the globe, *tolerance* in meters. An edge is the
      shortest path between its two points, and borders that meet at longitude 180 are neighbors.
    - A projected coordinate system, or none: in the plane, *tolerance* in the units of the coordinates (meters for
      most projections).

    Parameters
    ----------
    geometries : GeoDataFrame or GeoSeries
        Polygons and MultiPolygons. Empty and missing geometries and polygons without area are returned as they are.
    tolerance : float
        Largest distance that is closed, larger than 0.

    Returns
    -------
    GeoDataFrame or GeoSeries
        The same kind as the input, with its rows, index, columns and coordinate system. A ring that the joining does
        not change keeps its coordinates exactly, and a row without a changed ring keeps its geometry. Changed rows are
        two-dimensional.

    Raises
    ------
    TypeError
        If the input is not a GeoDataFrame or GeoSeries.
    ValueError
        If *tolerance* is not a finite number above 0, if a row is not a polygon, or, with longitude and latitude, if an
        edge spans more than 180 degrees of longitude.

    Warns
    -----
    UserWarning
        If all of a region is narrower than the tolerance, so that nothing of it is left: its row gets an empty polygon.

    Notes
    -----
    - A gap or a strait between two regions that is narrower than *tolerance* is closed, also where it is meant to be
      there.
    - A part or a hole that is narrower than *tolerance* can disappear.
    - Use a tolerance not much larger than the differences to close. One that is large compared with the distance
      between the points of the outlines can leave holes where an inlet was closed, or borders that cross.
    - Overlaps and gaps wider than *tolerance* stay. :func:`~carto_flow.geo_utils.validate_geometries` with
      ``coverage=True`` names the rows that still do not match.
    - Coastlines are not simplified: points of a region that no neighbor comes within *tolerance* of stay as they are.
    - On the globe, a long edge that follows a parallel in the data is read as the shortest path, which can be many
      kilometers from the parallel. Add points along such edges first, for example with ``shapely.segmentize``, if a
      neighbor has points along the parallel.

    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely.geometry import Polygon, box
    >>> from carto_flow.geo_utils import join_borders
    >>> neighbor = Polygon([(10.2, 0), (20, 0), (20, 10), (10.1, 10), (10.3, 5)])
    >>> gdf = gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[box(0, 0, 10, 10), neighbor])
    >>> joined = join_borders(gdf, tolerance=0.5)
    >>> round(joined.geometry[0].intersection(joined.geometry[1]).length, 1)
    10.0
    """
    import geopandas as gpd

    if not isinstance(geometries, (gpd.GeoDataFrame, gpd.GeoSeries)):
        raise TypeError("join_borders needs a GeoDataFrame or a GeoSeries")
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError(f"tolerance must be a finite number above 0, got {tolerance!r}")
    series = geometries.geometry
    values = np.asarray(series.values, dtype=object)
    present = ~(shapely.is_missing(values) | shapely.is_empty(values))
    bad = present & ~np.isin(shapely.get_type_id(values), (3, 6))
    if bad.any():
        raise ValueError(f"join_borders needs polygons; rows {series.index[bad].tolist()[:10]!r} have none")
    # a polygon without area, such as a region collapsed to a point, has no border
    rows = np.flatnonzero(present)
    rows = rows[shapely.area(values[rows]) > 0]

    out = values.copy()
    if len(rows):
        crs = None if series.crs is None else pyproj.CRS.from_user_input(series.crs)
        out[rows], empty = _joined(values[rows], float(tolerance), crs, series.index[rows])
        if empty:
            warnings.warn(
                f"join_borders: rows {series.index[rows[empty]].tolist()[:10]!r} are narrower than the tolerance and "
                "are empty now",
                UserWarning,
                stacklevel=2,
            )

    result = type(series)(out, index=series.index, crs=series.crs, name=series.name)
    if isinstance(geometries, gpd.GeoSeries):
        return result
    frame = geometries.copy()
    frame[series.name] = result
    return frame


def _joined(geometries: NDArray, tolerance: float, crs: pyproj.CRS | None, index: Any) -> tuple[NDArray, list[int]]:
    """The regions joined, and the positions of those of which nothing is left."""
    from .._map import plane, sphere
    from .._map.join import join_steps
    from .._map.map import Map
    from .._map.read import _check_span, _lonlat

    polygons, polygon_region = shapely.get_parts(geometries, return_index=True)
    rings, ring_polygon = shapely.get_rings(polygons, return_index=True)
    # the coordinates of every ring without its closing point
    given = [shapely.get_coordinates(ring)[:-1] for ring in rings]
    size = np.array([len(xy) for xy in given])
    offsets = np.concatenate([[0], np.cumsum(size)]).astype(np.int64)
    xy = np.concatenate(given)
    if not np.isfinite(xy).all():
        raise ValueError("invalid input: coordinates that are not finite")

    # the map has the region on the left of every ring: outlines counterclockwise, holes clockwise
    hole = np.concatenate([[False], ring_polygon[1:] == ring_polygon[:-1]])
    area = plane.ring_areas(xy, np.arange(len(xy)), offsets)[0]
    backwards = np.where(hole, area > 0, area < 0)
    order = np.concatenate([
        np.arange(offsets[r], offsets[r + 1])[:: -1 if backwards[r] else 1] for r in range(len(rings))
    ])

    geographic = crs is not None and crs.is_geographic
    if crs is not None and geographic:
        _check_span(xy, offsets, ring_polygon, polygon_region, index)
        position = _lonlat(xy, crs)
        pole = np.abs(position[:, 1]) >= 90.0
        position[pole, 0] = 0.0
    else:
        position = xy
    # one point for every position, in the order of the rings of the map
    unique, first, vertex = np.unique(position[order], axis=0, return_index=True, return_inverse=True)
    vertex = vertex.ravel().astype(np.int64)
    n = len(unique)
    map_ = Map(
        surface=sphere if geographic else plane,
        points=sphere.from_lonlat(unique) if geographic else unique,
        ring_vertices=vertex,
        ring_offsets=offsets,
        ring_polygon=ring_polygon.astype(np.int64),
        polygon_region=polygon_region.astype(np.int64),
        n_regions=len(geometries),
        added_from=np.full(n, -1),
        added_to=np.full(n, -1),
        added_at=np.zeros(n),
        everywhere=np.zeros(len(geometries), dtype=bool),
    )
    # a point on the cut at longitude 180 or at a pole stays there
    anchors = (np.abs(unique[:, 0]) >= 180.0) | (np.abs(unique[:, 1]) >= 90.0) if geographic else None
    points, label, inserts = join_steps(
        map_,
        tolerance / sphere.RADIUS if geographic else tolerance,
        mismatches_only=True,
        anchors=anchors,
    )

    # the coordinates of every point of the map: those of the input, converted only where a point has moved
    given_at = xy[order][first]
    at = given_at.copy()
    moved = (points != map_.points).any(axis=1)
    if moved.any():
        at[moved] = sphere.to_lonlat(points[moved]) if geographic else points[moved]
    if anchors is not None:
        # a point that has moved onto one on the cut or a pole takes the coordinates of that one
        anchored = {tuple(map_.points[i]): i for i in np.flatnonzero(anchors)}
        for v in np.flatnonzero(moved):
            if (i := anchored.get(tuple(points[v]))) is not None:
                at[v] = given_at[i]

    new_rings: list[NDArray | None] = []
    changed = np.zeros(len(rings), dtype=bool)
    for r in range(len(rings)):
        entries: list[_Vertex] = []
        for k in range(offsets[r], offsets[r + 1]):
            own = int(vertex[k])
            v = int(label[k])
            if v == own and not moved[v]:
                entries.append((v, own, False, xy[order[k]]))
            else:
                entries.append((v, own, True, _near(at[v], xy[order[k]], geographic)))
            for v in inserts.get(int(k), []):
                entries.append((v, -1, True, _near(at[v], entries[-1][3], geographic)))
        entries = _cleaned(entries)
        coordinates: NDArray = np.array([e[3] for e in entries]).reshape(-1, 2)
        if backwards[r]:
            # back to the direction of the input, from the same first point
            coordinates = coordinates[::-1]
        if np.array_equal(coordinates, given[r]):
            new_rings.append(given[r])
            continue
        changed[r] = True
        gone = (
            len({e[0] for e in entries}) < 3
            or plane.ring_areas(coordinates, np.arange(len(coordinates)), np.array([0, len(coordinates)]))[0][0] == 0
        )
        new_rings.append(None if gone else coordinates)

    out = geometries.copy()
    empty: list[int] = []
    for g in np.unique(polygon_region[ring_polygon[changed]]):
        parts = []
        for p in np.flatnonzero(polygon_region == g):
            own_rings = np.flatnonzero(ring_polygon == p)
            outline = new_rings[own_rings[0]]
            if outline is not None:
                holes = [ring for i in own_rings[1:] if (ring := new_rings[i]) is not None]
                parts.append(Polygon(outline, holes))
        if geometries[g].is_valid:
            # a ring that closed on itself where an inlet was joined; the other parts keep their place
            parts = [q for part in parts for q in (_repaired(part) if not part.is_valid else [part])]
        if not parts:
            empty.append(int(g))
            out[g] = Polygon()
        elif len(parts) == 1 and geometries[g].geom_type == "Polygon":
            out[g] = parts[0]
        else:
            out[g] = MultiPolygon(parts)
    return out, empty


def _repaired(polygon: Polygon) -> list[Polygon]:
    return list(shapely.get_parts(repair_polygons([polygon])[0]))


# a vertex of a new ring: its point, the point it was (-1 for an inserted one), whether it changed, its coordinates
_Vertex = tuple[int, int, bool, NDArray]


def _near(coordinates: NDArray, reference: NDArray, geographic: bool) -> NDArray:
    """A point of the globe with the longitude that continues the ring at *reference*."""
    if not geographic:
        return coordinates
    turns = np.round((reference[0] - coordinates[0]) / 360.0)
    return coordinates + np.array([360.0 * turns, 0.0])


def _cleaned(entries: list[_Vertex]) -> list[_Vertex]:
    """The ring without the repeated points and the spurs (a, b, a) that joining made.

    Those of the input stay, such as the two vertices of a ring at a pole.
    """

    def repeat(u: _Vertex, v: _Vertex) -> bool:
        return u[0] == v[0] and (u[1] != v[1] or u[1] < 0)

    out: list[_Vertex] = []
    for entry in entries:
        if out and repeat(out[-1], entry):
            continue
        if len(out) > 1 and entry[0] == out[-2][0] and (entry[2] or out[-1][2] or out[-2][2]):
            out.pop()
            continue
        out.append(entry)
    # the same across the end of the ring
    while len(out) > 2:
        if repeat(out[-1], out[0]) or (out[-2][0] == out[0][0] and (out[-2][2] or out[-1][2] or out[0][2])):
            out.pop()
        elif out[-1][0] == out[1][0] and (out[-1][2] or out[0][2] or out[1][2]):
            out.pop(0)
        else:
            break
    return out
