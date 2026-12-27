"""
The ``projection=`` argument of the cartogram functions: which coordinates a cartogram is computed in.

:func:`resolve_projection` turns the argument and the data into a :class:`Resolution`, which converts the input to
the coordinates of the computation (:meth:`~Resolution.forward`) and the results back to the coordinate system of the
input (:meth:`~Resolution.backward`).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .densify import segmentize_exact_array
from .reprojection import cut_elsewhere, to_input, to_map
from .sphere import DEFAULT_DENSIFY, _Inverse, _OutsideProjection, _unit_vectors, area_distortion, to_lonlat
from .validity import _AREA_DISTORTION_WARNING

__all__ = ["Resolution", "resolve_projection"]

#: With ``"auto"``, data within a cap of this radius (degrees) is projected around the middle of the cap; larger data
#: uses the sphere.
SPHERE_RADIUS = 80.0

#: What an error about shapes beyond the outline of a map adds to the rows.
_NO_POSITION = (
    "Results are returned in the coordinate system of the input, and shapes beyond the outline of the map have none "
    "there. Methods with a sphere mode avoid this with projection='sphere'."
)

#: Longitudes this close (degrees) to 180 or -180 are on the cut, and latitudes this close are the same.
_CUT_TOLERANCE = 1e-6
#: The map joins the two sides of longitude 180 at a latitude where their positions differ by less (meters).
_CUT_GAP = 1e-3


@dataclass(frozen=True, eq=False)
class AddedPoints:
    """Points added to edges in the conversion to a projection, in its coordinates.

    Attributes
    ----------
    points : numpy.ndarray
        ``(n, 2)`` positions of the added points.
    start, end : numpy.ndarray
        ``(n, 2)`` positions of the ends of the edge of the input that every point is on.
    at : numpy.ndarray
        Where on the edge the point is, from 0 at *start* to 1 at *end*.
    """

    points: NDArray[np.float64]
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    at: NDArray[np.float64]


@dataclass(frozen=True)
class Resolution:
    """The coordinates of a computation.

    Attributes
    ----------
    sphere : bool
        The method for the sphere is used.
    crs : pyproj.CRS or None
        The projection that the planar method runs in; None on the sphere and for data without a coordinate system.
    input_crs : pyproj.CRS or None
        The coordinate system of the input, which results are returned in.
    """

    sphere: bool
    crs: pyproj.CRS | None
    input_crs: pyproj.CRS | None

    @property
    def used(self) -> Any:
        """What a result records as its ``projection``: ``"sphere"``, a CRS, or None."""
        return "sphere" if self.sphere else self.crs

    @property
    def reprojected(self) -> bool:
        """Whether the computation runs in another coordinate system than the input's."""
        return not self.sphere and self.crs is not None and self.crs != self.input_crs

    def forward(self, data: Any) -> Any:
        """A GeoDataFrame or GeoSeries in the coordinates of the computation (unchanged on the sphere).

        Vertices are added along long edges, so that :meth:`backward` can convert vertex by vertex and a region keeps
        its area on the earth. Where two edges would cross as straight lines of the projection although they do not meet
        in *data*, points are added on them first, along the shortest paths for longitude and latitude and along the
        straight lines of a projected input.
        """
        return self.forward_marked(data)[0]

    def forward_marked(self, data: Any) -> tuple[Any, AddedPoints | None]:
        """:meth:`forward`, with the points added where edges would cross, or None if there are none."""
        if data is None or self.crs is None or not self.reprojected:
            return data, None
        if data.crs is None:
            data = data.set_crs(self.input_crs)
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return data.to_crs(self.crs), None
        given = np.asarray(data.geometry.values, dtype=object)
        pointed, marks = _points_where_crossing(given, data.crs, self.crs, data.index)
        return self._forward_polygons(data if marks is None else _with_geometries(data, pointed)), marks

    def _forward_polygons(self, data: Any) -> Any:
        """*data* in the coordinates of the computation, with points added along long edges."""
        assert self.crs is not None  # noqa: S101
        # polygons of the input or of the computation's map are cut elsewhere than at longitude 180
        if cut_elsewhere(self.crs) or cut_elsewhere(data.crs):
            out = to_map(data, self.crs)
        elif data.crs.is_geographic:
            out = _to_crs_joined(data, self.crs)
        else:
            out = data.to_crs(self.crs)
        geometries = np.asarray(out.geometry.values, dtype=object).copy()
        # a polygon collapsed to a point has no edges
        edges = ~((shapely.area(geometries) == 0) & (shapely.length(geometries) == 0))
        edges &= ~shapely.is_missing(geometries)
        unit = self.crs.axis_info[0].unit_conversion_factor
        geometries[edges] = _densify(geometries[edges], DEFAULT_DENSIFY / unit)
        return _with_geometries(out, geometries)

    def backward(self, data: Any) -> Any:
        """A GeoDataFrame or GeoSeries in the coordinates of the computation, in the coordinate system of the input.

        Polygons are split at longitude 180 where the input system is longitude and latitude, and at the edge of the map
        where it is a projection whose edge is a line of longitude (see :func:`~.reprojection.reproject`). From the sphere to a
        projection, points are added along the shortest paths of edges whose straight segments in the projection would
        cross although the shortest paths do not, and along edges on a pole that the projection draws as a curve.

        Raises
        ------
        ValueError
            If polygons reach beyond the outline of the map of the computation, so that they have no coordinates in
            the input system.
        """
        if data is None or self.input_crs is None:
            return data
        if self.sphere:  # the sphere methods return longitude and latitude
            if self.input_crs.is_geographic:
                return data
            if not data.geom_type.isin(["Point", "MultiPoint"]).all():
                data = _along_curved_poles(data, self.input_crs)
                given = np.asarray(data.geometry.values, dtype=object)
                pointed, marks = _points_where_crossing(given, data.crs, self.input_crs, data.index, computed=True)
                if marks is not None:
                    data = _with_geometries(data, pointed)
            return to_input(data, self.input_crs)
        if not self.reprojected:
            return data
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return data.to_crs(self.input_crs)
        try:
            # a map cut elsewhere than at longitude 180 has no use for a split there
            return to_input(to_lonlat(data, densify=None, split=not cut_elsewhere(self.input_crs)), self.input_crs)
        except _OutsideProjection as error:
            raise ValueError(f"{error}. {_NO_POSITION}") from None


def warn_off_the_map(geometries: Any, crs: Any, stacklevel: int = 3) -> None:
    """Warn if shapes computed in the projection *crs* reach beyond the area that it covers.

    Such shapes are numbers in the plane of the map, not places on the earth. Nothing is done for data without a
    projection.
    """
    if geometries is None or crs is None or not pyproj.CRS(crs).is_projected:
        return
    coordinates, shape = shapely.get_coordinates(np.asarray(geometries, dtype=object), return_index=True)
    finite = np.isfinite(coordinates).all(axis=1)
    coordinates, shape = coordinates[finite], shape[finite]
    off = ~_Inverse(pyproj.CRS(crs)).covers(coordinates)
    if off.any():
        warnings.warn(
            f"{len(np.unique(shape[off]))} shape(s) reach beyond the outline of the map of the projection "
            f"{pyproj.CRS(crs).name!r} and have no position on the earth. Methods with a sphere mode avoid this with "
            "projection='sphere'.",
            UserWarning,
            stacklevel=stacklevel,
        )


def measured_on_earth(projection: Any, frame: Any) -> bool:
    """Whether areas of a result have to be measured on the earth: it is not in the coordinates it was computed in."""
    if isinstance(projection, str):  # "sphere"
        return True
    return projection is not None and frame.crs != projection


def _to_crs_joined(source: Any, crs: Any) -> Any:
    """*source* (longitude and latitude) in *crs*, with the parts of regions split at longitude 180 joined.

    At the latitudes where the map of *crs* puts both sides of longitude 180 in the same place, both sides get the same
    vertices before the projection, so that they have the same coordinates after it.
    """
    geometries = np.asarray(source.geometry.values, dtype=object)
    bounds = shapely.bounds(geometries)
    split = np.flatnonzero((bounds[:, 0] <= -180.0 + _CUT_TOLERANCE) & (bounds[:, 2] >= 180.0 - _CUT_TOLERANCE))
    if not len(split):
        return source.to_crs(crs)
    coordinates = shapely.get_coordinates(geometries)
    latitudes = np.unique(coordinates[np.abs(np.abs(coordinates[:, 0]) - 180.0) <= _CUT_TOLERANCE, 1])
    latitudes = latitudes[np.diff(latitudes, prepend=-np.inf) > _CUT_TOLERANCE]
    transformer = pyproj.Transformer.from_crs(source.crs, crs, always_xy=True)
    east, west = (np.array(transformer.transform(np.full(len(latitudes), x), latitudes)) for x in (180.0, -180.0))
    with np.errstate(invalid="ignore"):  # a side may have no position on the map
        gap = np.hypot(*(east - west)) * pyproj.CRS(crs).axis_info[0].unit_conversion_factor
    latitudes = latitudes[gap <= _CUT_GAP]
    if not len(latitudes):
        return source.to_crs(crs)
    cut = np.array([_match_at_180(geometry, latitudes) for geometry in geometries], dtype=object)
    out = _with_geometries(source, cut).to_crs(crs)
    joined = np.asarray(out.geometry.values, dtype=object).copy()
    for i in split:
        parts = shapely.make_valid(shapely.get_parts(joined[i]), method="structure", keep_collapsed=False)
        joined[i] = shapely.union_all(parts)
    return _with_geometries(out, joined)


def _match_at_180(geometry: Any, latitudes: NDArray) -> Any:
    """*geometry* with its vertices on longitude -180 or 180 as the other side has them after projection.

    At the sorted *latitudes*, vertices move to longitude 180, and edges along longitude -180 or 180 get a vertex at
    every one of these latitudes that they pass.
    """
    if geometry is None or geometry.geom_type not in ("Polygon", "MultiPolygon"):
        return geometry
    coordinates = shapely.get_coordinates(geometry)
    if not (np.abs(np.abs(coordinates[:, 0]) - 180.0) <= _CUT_TOLERANCE).any():
        return geometry

    def ring(xy: NDArray) -> NDArray:
        x, y = xy[:, 0], xy[:, 1]
        cut = np.abs(np.abs(x) - 180.0) <= _CUT_TOLERANCE
        out = xy.copy()
        nearest = np.clip(np.searchsorted(latitudes, y - _CUT_TOLERANCE), 0, len(latitudes) - 1)
        matched = cut & (np.abs(latitudes[nearest] - y) <= _CUT_TOLERANCE)
        out[matched] = np.column_stack([np.full(matched.sum(), 180.0), latitudes[nearest[matched]]])
        # edges that run along one side of the cut; an edge from -180 to 180 goes around the globe instead
        along = np.flatnonzero(cut[:-1] & cut[1:] & (np.sign(x[:-1]) == np.sign(x[1:])))
        positions, added = [], []
        for k in along:
            low, high = sorted((y[k], y[k + 1]))
            between = latitudes[(latitudes > low + _CUT_TOLERANCE) & (latitudes < high - _CUT_TOLERANCE)]
            if y[k] > y[k + 1]:
                between = between[::-1]
            positions += [k + 1] * len(between)
            added += [(180.0, latitude) for latitude in between]
        return np.insert(out, positions, added, axis=0) if added else out

    return _map_sequences(geometry, ring)


def _map_sequences(geometry: Any, function: Any) -> Any:
    """*geometry* with *function* applied to the coordinates of every ring and line; points stay."""
    if geometry is None or geometry.is_empty or geometry.geom_type in ("Point", "MultiPoint"):
        return geometry
    if geometry.geom_type == "Polygon":
        rings = [function(shapely.get_coordinates(ring)) for ring in (geometry.exterior, *geometry.interiors)]
        return shapely.Polygon(rings[0], rings[1:])
    if geometry.geom_type in ("LineString", "LinearRing"):
        return type(geometry)(function(shapely.get_coordinates(geometry)))
    return type(geometry)([_map_sequences(part, function) for part in geometry.geoms])


def _points_where_crossing(
    geometries: NDArray, source: Any, target: Any, index: Any, computed: bool = False
) -> tuple[NDArray, AddedPoints | None]:
    """*geometries* with points on the edges whose straight segments in *target* cross where the edges do not.

    All edges of all polygons are tested against each other (see :func:`~carto_flow._map.untangle.untangle`), and every
    polygon that has an edge gets its points. Where edges cross with any number of points, a ``UserWarning`` names the
    rows.

    With *computed*, *geometries* is a result of the sphere: its edges mean shortest paths, whatever their straight
    lines in longitude and latitude do, and where the paths cross, the computation laid regions over each other, which
    is not reported. Returns the geometries, unchanged where nothing is added, and the added points in *target*.
    """
    from .._map import sphere
    from .._map.read import _share_region
    from .._map.untangle import untangle

    source = pyproj.CRS(source)
    rows = np.flatnonzero(np.isin(shapely.get_type_id(geometries), (3, 6)) & ~shapely.is_empty(geometries))
    rings = shapely.get_rings(shapely.get_parts(geometries[rows]))
    if not len(rings):
        return geometries, None
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    # sorted by x, then y; numbers sort much faster than rows
    number, vertex = np.unique(xy[:, 0] + 1j * xy[:, 1], return_inverse=True)
    unique = np.column_stack([number.real, number.imag])
    vertex = vertex.ravel()
    segment = np.flatnonzero(ring[1:] == ring[:-1])
    ends = np.sort(np.column_stack([vertex[segment], vertex[segment + 1]]), axis=1)
    key, edge = np.unique(ends[:, 0] * len(unique) + ends[:, 1], return_inverse=True)
    pairs = np.column_stack(np.divmod(key, len(unique)))
    edge = edge.ravel()
    # every edge from its lower end, so that both sides of a border get the same points
    low, high = unique[pairs[:, 0]], unique[pairs[:, 1]]
    transformer = pyproj.Transformer.from_crs(source, target, always_xy=True)

    def project(positions: NDArray) -> NDArray:
        return np.column_stack(transformer.transform(positions[:, 0], positions[:, 1]))

    def units(edges: NDArray) -> tuple[NDArray, NDArray]:
        """Unit vectors of the ends of the *edges*."""
        return sphere.from_lonlat(low[edges]), sphere.from_lonlat(high[edges])

    def between(edges: NDArray, t: NDArray) -> NDArray:
        """Positions in *source* at the fractions *t* of the *edges*."""
        if not source.is_geographic:
            return low[edges] + t[:, None] * (high[edges] - low[edges])
        out = sphere.to_lonlat(sphere.interpolate(*units(edges), t))
        out[:, 0] += 360.0 * np.round((low[edges, 0] - out[:, 0]) / 360.0)
        return out

    def cuts(edges: NDArray, pieces: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        start = np.concatenate([[0], np.cumsum(pieces - 1)])
        of = np.repeat(np.arange(len(edges)), pieces - 1)
        return start, edges[of], (np.arange(start[-1]) - start[of] + 1) / pieces[of]

    def inner(edges: NDArray, pieces: NDArray) -> tuple[NDArray, NDArray]:
        start, edge_of_point, t = cuts(edges, pieces)
        return start, project(between(edge_of_point, t))

    projected = project(unique)
    begin, end = projected[pairs[:, 0]], projected[pairs[:, 1]]

    def drawn() -> NDArray:
        out = pairs[:, 0] != pairs[:, 1]
        if source.is_geographic:
            # edges with no shortest path of their own: along a pole, and the long way around
            on_pole = (np.abs(low[:, 1]) >= 90.0 - _CUT_TOLERANCE) & (np.abs(high[:, 1]) >= 90.0 - _CUT_TOLERANCE)
            out &= ~on_pole & (np.abs(high[:, 0] - low[:, 0]) < 180.0)
        # an edge that the projection cuts apart is no line in it: its middle is far from the middle of its ends
        middle = project(between(np.arange(len(pairs)), np.full(len(pairs), 0.5)))
        with np.errstate(invalid="ignore"):
            off = np.linalg.norm(middle - 0.5 * (begin + end), axis=1)
            return out & (off <= 0.25 * np.linalg.norm(end - begin, axis=1))

    tolerance = 1e-9 if source.is_geographic else 1e-6 / source.axis_info[0].unit_conversion_factor

    ring_of_row = np.repeat(rows, shapely.get_num_geometries(geometries[rows]))
    ring_of_row = np.repeat(ring_of_row, shapely.get_num_interior_rings(shapely.get_parts(geometries[rows])) + 1)
    row_of_segment = ring_of_row[ring[segment]]

    def paths_cross(found: NDArray) -> NDArray:
        i, j = found[:, 0], found[:, 1]
        crossed = sphere.arcs_cross(*units(i), *units(j))
        return crossed if computed else crossed & ~_share_region(found, edge, row_of_segment)

    pieces, unresolved = untangle(
        np.ones(len(pairs), dtype=np.int64),
        inner,
        begin,
        end,
        np.stack([low, high], axis=1),
        source.is_geographic,
        tolerance,
        drawn,
        paths_cross if source.is_geographic else None,
        given_meet=not computed,
    )
    if len(unresolved) and not computed:
        crossed = index[np.unique(row_of_segment[np.isin(edge, unresolved)])].tolist()
        warnings.warn(
            f"rows {crossed[:10]!r}{' and others' if len(crossed) > 10 else ''} have edges that cross in the "
            "projection although they do not meet as given. Neighbors need the same points on a shared border.",
            UserWarning,
            stacklevel=4,
        )
    refined = np.flatnonzero(pieces > 1)
    if not len(refined):
        return geometries, None
    start, of, t = cuts(np.arange(len(pairs)), pieces)
    position = between(of, t)

    count = pieces[edge] - 1
    changed = np.unique(ring_of_row[ring[segment[count > 0]]])
    # the rings with the points of their edges, in the direction of the ring
    added: list[list] = [[] for _ in range(len(rings))]
    for k in np.flatnonzero(count).tolist():
        i, e = segment[k], edge[k]
        inside = position[start[e] : start[e + 1]]
        added[ring[i]].append((i, inside if vertex[i] == pairs[e, 0] else inside[::-1]))
    first = np.concatenate([[0], np.cumsum(np.bincount(ring, minlength=len(rings)))])
    new_rings = []
    for r in range(len(rings)):
        sequence, last = [], first[r]
        for i, inside in added[r]:
            sequence += [xy[last : i + 1], inside]
            last = i + 1
        new_rings.append(np.vstack([*sequence, xy[last : first[r + 1]]]))

    out = geometries.copy()
    ring_number = 0
    for row in rows.tolist():
        parts = []
        for polygon in shapely.get_parts(geometries[row]):
            n = 1 + shapely.get_num_interior_rings(polygon)
            parts.append(shapely.Polygon(new_rings[ring_number], new_rings[ring_number + 1 : ring_number + n]))
            ring_number += n
        if row in changed:
            out[row] = parts[0] if geometries[row].geom_type == "Polygon" else shapely.MultiPolygon(parts)
    marks = AddedPoints(points=project(position), start=projected[pairs[of, 0]], end=projected[pairs[of, 1]], at=t)
    return out, marks


def _densify(geometries: NDArray, length: float) -> NDArray:
    """*geometries* with vertices added so that no edge is longer than *length*.

    The vertices of an edge are computed from the same end in both directions, so that two regions that share the edge
    get the same coordinates.
    """

    def sequence(xy: NDArray) -> NDArray:
        start, end = xy[:-1], xy[1:]
        with np.errstate(invalid="ignore"):
            count = np.ceil(np.hypot(*(end - start).T) / length)
        count = np.where(np.isfinite(count), np.maximum(count, 1), 1).astype(int)
        if (count == 1).all():
            return xy
        backwards = (start[:, 0] > end[:, 0]) | ((start[:, 0] == end[:, 0]) & (start[:, 1] > end[:, 1]))
        first = np.where(backwards[:, None], end, start)
        last = np.where(backwards[:, None], start, end)
        edge = np.repeat(np.arange(len(count)), count)
        step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        along = np.where(backwards[edge], count[edge] - step, step) / count[edge]
        with np.errstate(invalid="ignore"):
            out = first[edge] + (last - first)[edge] * along[:, None]
        out[step == 0] = start
        return np.vstack([out, xy[-1:]])

    return np.array([_map_sequences(geometry, sequence) for geometry in geometries], dtype=object)


def _along_curved_poles(data: Any, target: Any) -> Any:
    """*data* (longitude and latitude) with points every degree along its edges on a pole that *target* draws as a
    curve, as a conic projection does; a straight line between the two ends of such an edge leaves the pole.

    Returns *data* itself where no geometry reaches a pole.
    """
    geometries = np.asarray(data.geometry.values, dtype=object)
    bounds = shapely.bounds(geometries)
    at_pole = np.flatnonzero((bounds[:, 1] <= -90.0 + _CUT_TOLERANCE) | (bounds[:, 3] >= 90.0 - _CUT_TOLERANCE))
    if not len(at_pole):
        return data
    target = pyproj.CRS.from_user_input(target)
    forward = pyproj.Transformer.from_crs(data.crs, target, always_xy=True)
    meters = target.axis_info[0].unit_conversion_factor

    def straight(a: NDArray, b: NDArray) -> NDArray:
        """Which edges get no points: all but those on a pole whose ends and middle are not on one line in *target*."""
        pole = (np.abs(a[:, 1]) >= 90.0 - _CUT_TOLERANCE) & (np.abs(b[:, 1] - a[:, 1]) <= _CUT_TOLERANCE)
        whole = np.ones(len(a), dtype=bool)
        rows = np.flatnonzero(pole)
        if len(rows):
            points = np.vstack([a[rows], b[rows], 0.5 * (a[rows] + b[rows])])
            start, end, middle = np.column_stack(forward.transform(*points.T)).reshape(3, len(rows), 2)
            with np.errstate(invalid="ignore"):
                whole[rows] = ~(np.hypot(*(middle - 0.5 * (start + end)).T) * meters > 1.0)
        return whole

    out = geometries.copy()
    out[at_pole] = segmentize_exact_array(geometries[at_pole], 1.0, straight)
    return _with_geometries(data, out)


def _with_geometries(data: Any, geometries: NDArray) -> Any:
    """A copy of a GeoDataFrame or GeoSeries with other geometries."""
    import geopandas as gpd

    series = gpd.GeoSeries(geometries, index=data.index, crs=data.crs)
    if not hasattr(data, "set_geometry"):
        return series.rename(data.name)
    out = data.copy()
    out[data.geometry.name] = series
    return out


def _enclosing_cap(geometries: NDArray) -> tuple[float, float, float]:
    """Longitude, latitude and radius (degrees) of a small cap that holds all vertices."""
    coordinates = shapely.get_coordinates(geometries)
    coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
    if not len(coordinates):
        return 0.0, 0.0, 0.0
    points = _unit_vectors(coordinates[:, 0], coordinates[:, 1])
    center = points.mean(axis=0)
    center = center / np.linalg.norm(center) if np.linalg.norm(center) > 1e-12 else points[0]
    # Step towards the farthest point with shrinking steps; this approaches the smallest enclosing cap.
    best, smallest = center, -1.0
    for step in range(1, 201):
        cosines = points @ center
        farthest = int(np.argmin(cosines))
        if cosines[farthest] > smallest:
            best, smallest = center, float(cosines[farthest])
        center = center + (points[farthest] - center) / (step + 1)
        center = center / np.linalg.norm(center)
    x, y, z = best
    return (
        float(np.degrees(np.arctan2(y, x))),
        float(np.degrees(np.arctan2(z, np.hypot(x, y)))),
        float(np.degrees(np.arccos(np.clip(smallest, -1.0, 1.0)))),
    )


def _cap_of(gdf: Any) -> tuple[float, float, float]:
    """:func:`_enclosing_cap` of the geometries of a GeoDataFrame with a coordinate system."""
    lonlat = gdf.geometry.to_crs(gdf.crs.geodetic_crs) if gdf.crs.is_projected else gdf.geometry
    return _enclosing_cap(np.asarray(lonlat.values, dtype=object))


def fits_flat_projection(gdf: Any) -> bool:
    """Whether the data is small enough for one local projection, as ``projection="auto"`` decides it."""
    return gdf.crs is not None and _cap_of(gdf)[2] <= SPHERE_RADIUS


def _laea(lon: float, lat: float) -> pyproj.CRS:
    """A named Lambert azimuthal equal-area projection centered on a point."""
    definition = pyproj.CRS.from_proj4(
        f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs"
    ).to_json_dict()
    definition["name"] = f"Equal-area projection centered on longitude {lon}, latitude {lat}"
    return pyproj.CRS.from_json_dict(definition)


def _is_equal_area(geometries: NDArray, crs: pyproj.CRS) -> bool:
    if not crs.is_projected:
        return False
    distortion = area_distortion(geometries, crs)
    return not distortion > _AREA_DISTORTION_WARNING  # also when it cannot be measured


def resolve_projection(
    gdf: Any,
    projection: Any = "auto",
    *,
    unsupported: Sequence[str] = (),
    method: str = "this method",
    has_sphere: bool = True,
    auto_sphere: bool = True,
    stacklevel: int = 3,
) -> Resolution:
    """The coordinates in which a cartogram of *gdf* is computed.

    Parameters
    ----------
    gdf : GeoDataFrame
        The input regions.
    projection : "auto", None, "sphere" or an equal-area CRS
        The ``projection`` argument of the caller.
    unsupported : sequence of str
        Names of the given arguments and options that the sphere method does not support.
    method : str
        Name of the cartogram type, for messages.
    has_sphere : bool
        Whether the cartogram type has a method for the sphere.
    auto_sphere : bool
        Whether ``"auto"`` may choose the sphere, for data that covers too much of the earth for one local
        projection. With False, ``"auto"`` chooses the Equal Earth projection, and the sphere is used only when
        asked for with ``"sphere"``. Ignored without *has_sphere*.
    stacklevel : int
        ``stacklevel`` of the warning, counted from this function.
    """
    input_crs = getattr(gdf, "crs", None)
    if projection is None:
        return Resolution(False, input_crs, input_crs)
    if not has_sphere:
        reason = f"{method} has no method for the sphere"
    elif unsupported:
        reason = f"the sphere method of {method} does not support {', '.join(unsupported)}"
    else:
        reason = ""
    geometries = np.empty(0, dtype=object) if input_crs is None else np.asarray(gdf.geometry.values, dtype=object)

    if isinstance(projection, str) and projection == "sphere":
        if input_crs is None:
            raise ValueError("projection='sphere' needs input with a coordinate system")
        if reason:
            raise ValueError(f"projection='sphere': {reason}")
        return Resolution(True, None, input_crs)

    if not (isinstance(projection, str) and projection == "auto"):
        crs = pyproj.CRS.from_user_input(projection)
        if input_crs is None:
            raise ValueError("projection needs input with a coordinate system")
        present = geometries[~(shapely.is_missing(geometries) | shapely.is_empty(geometries))]
        if crs.is_geographic or not _is_equal_area(np.asarray(gdf.geometry.to_crs(crs).values, dtype=object), crs):
            raise ValueError(
                f"projection={crs.name!r} is not equal-area for these {len(present)} regions; pass an equal-area "
                "coordinate system, 'auto', or None to compute on the coordinates as given"
            )
        return Resolution(False, crs, input_crs)

    if input_crs is None or _is_equal_area(geometries, input_crs):
        return Resolution(False, input_crs, input_crs)

    lon, lat, radius = _cap_of(gdf)
    if radius <= SPHERE_RADIUS:
        crs = _laea(round(lon, 3), round(lat, 3))
        _report(
            f"in a Lambert azimuthal equal-area projection centered on longitude {round(lon, 3)}, latitude "
            f"{round(lat, 3)}, because the input coordinates are not equal-area",
            stacklevel + 1,
        )
        return Resolution(False, crs, input_crs)
    wide = "because the data covers too much of the earth for one local projection"
    if not has_sphere:
        _report(f"in the Equal Earth projection (EPSG:8857), {wide} and {reason}", stacklevel + 1)
        return Resolution(False, pyproj.CRS.from_epsg(8857), input_crs)
    if not auto_sphere:
        _report(
            f"in the Equal Earth projection (EPSG:8857), {wide}; {method} uses the sphere only with "
            "projection='sphere'",
            stacklevel + 1,
        )
        return Resolution(False, pyproj.CRS.from_epsg(8857), input_crs)
    if reason:
        raise ValueError(
            f"projection='auto' computes this data on the sphere, {wide}, but {reason}. Leave that out, or pass "
            "projection=None (the coordinates as given) or an equal-area coordinate system."
        )
    _report(f"on the sphere, {wide}", stacklevel + 1)
    return Resolution(True, None, input_crs)


def _report(choice: str, stacklevel: int) -> None:
    """Warn about what ``"auto"`` chose, where that is not the coordinates as given."""
    warnings.warn(
        f"projection='auto': computing {choice}; results are in the coordinate system of the input. Pass projection= "
        "to choose: an equal-area coordinate system, 'sphere' or None.",
        UserWarning,
        stacklevel=stacklevel,
    )
