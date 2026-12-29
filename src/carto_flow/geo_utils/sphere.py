"""
Areas on the earth: equal-area projections, conversion to longitude and latitude, and geodesic areas.

A cartogram is computed in a plane. On an equal-area projection, areas in the plane equal areas on the earth, and the
result can be put back on the earth: :func:`to_lonlat` adds vertices along the edges in the plane, converts them to
longitude and latitude and splits polygons at the antimeridian. :func:`geodesic_area` and
:func:`check_geodesic_areas` measure the areas on the ellipsoid of the coordinate system.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pyproj
import shapely
from numpy.typing import ArrayLike, NDArray
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from .densify import segmentize_exact_array
from .interior import interior_point

__all__ = [
    "AreaCheck",
    "area_distortion",
    "check_geodesic_areas",
    "equal_area_crs",
    "geodesic_area",
    "to_lonlat",
]

#: Default longest edge, in meters, before an edge is converted to longitude and latitude.
DEFAULT_DENSIFY = 25_000.0

# Longitudes this close to the antimeridian (degrees) are moved onto it, to avoid slivers when splitting.
_SEAM_SNAP = 1e-9
# A vertex this close (meters in the projection) to the edge of a map that is cut elsewhere than at longitude 180 is on
# it; the latitudes of two such vertices this close (degrees, about as far) are one.
_EDGE_DISTANCE = 1.0
_EDGE_LATITUDE = 1e-5
# Longitude (degrees) from the edge at which its two sides are told apart, the longest step along it, and how far
# (degrees) from their place the inverse of a projection can put the points on it.
_EDGE_SIDE = 1e-9
_EDGE_STEP = 0.2
_EDGE_SNAP = 3e-5
# A vertex closer than this to a pole, in degrees of latitude, is on it.
_POLE_TOLERANCE = 1e-5
# The share of the edge where the inverse does not give the pole itself: it is off within meters of the pole.
_INEXACT_POLE_PROBE = 1e-2
# Share of an edge from a pole vertex at which its longitude is read, and the longitude difference in degrees below
# which the longitude of the vertex itself is kept.
_POLE_PROBE = 1e-4
_POLE_SNAP = 1e-2
# The inverse of a projection is not exact next to a pole and on longitude 180: a vertex there can come back a little
# beside it (the pole as latitude -89.999993 in Equal Earth). A vertex this close in degrees (11 m of latitude) is on
# the pole or on longitude 180 if the position of that is this close to the vertex in meters in the projection. The
# distance is larger for a pole, whose position is off by centimeters in oblique projections.
_CUT_DEGREES = 1e-4
_POLE_DISTANCE = 0.5
_SEAM_DISTANCE = 1e-3

# A projection puts a pole at infinity if a point this close to it (degrees, 11 cm) is farther from the origin than
# any map of the whole earth is wide (meters), or has no coordinates.
_BY_THE_POLE = 1e-6
_AT_INFINITY = 5e7

# Data that reaches farther than this from its center (degrees) gets no azimuthal projection centered on it.
_LARGEST_LAEA = 150.0
# Degrees between the points added to an edge that is straight in longitude and latitude, so that the arcs between them
# stay within 1 m of it.
_ARC = 0.1


def equal_area_crs(
    kind: Literal["cylindrical", "laea"] = "cylindrical", *, lon_0: float = 0.0, lat_0: float = 0.0, data: Any = None
) -> pyproj.CRS:
    """An equal-area coordinate system in meters on the WGS 84 ellipsoid.

    Parameters
    ----------
    kind : {"cylindrical", "laea"}, default "cylindrical"
        ``"cylindrical"`` is the Lambert cylindrical equal-area projection, a rectangle that covers the whole earth,
        with strong shape distortion at high latitudes. ``"laea"`` is the Lambert azimuthal equal-area projection,
        with low shape distortion near its center; for a continent or a country.
    lon_0 : float, default 0.0
        Central meridian, or longitude of the center.
    lat_0 : float, default 0.0
        Latitude of the center; for ``"laea"`` only.
    data : GeoDataFrame or GeoSeries, optional
        Center ``"laea"`` on these geometries, in longitude and latitude or any projection, instead of giving
        ``lon_0`` and ``lat_0``. The center is their area centroid on the sphere.

    Returns
    -------
    pyproj.CRS

    Raises
    ------
    ValueError
        If ``data`` reaches farther than 150 degrees from its center, as data of the whole earth does.
    """
    if data is not None:
        if kind != "laea" or lon_0 != 0 or lat_0 != 0:
            raise ValueError("data centers kind='laea'; it cannot be combined with lon_0 or lat_0")
        if getattr(data, "crs", None) is None:
            raise ValueError("data needs a coordinate system")
        lonlat = to_lonlat(data) if data.crs.is_projected else data
        geometries = np.asarray(lonlat.geometry, dtype=object)
        lon_0, lat_0 = (round(value, 3) for value in _central_point(geometries))
        reach = _farthest_angle(geometries, lon_0, lat_0)
        if reach > _LARGEST_LAEA:
            raise ValueError(
                f"data reaches {reach:.0f} degrees from its center, so it covers most of the earth, and a Lambert "
                "azimuthal projection centered on it stretches the far side without limit. Use kind='cylindrical' for "
                "the whole earth."
            )
    if kind == "cylindrical":
        if lat_0 != 0:
            raise ValueError("lat_0 applies to kind='laea' only")
        projection = f"+proj=cea +lon_0={float(lon_0)}"
        name = f"Lambert cylindrical equal-area, central meridian {float(lon_0):g}"
    elif kind == "laea":
        projection = f"+proj=laea +lat_0={float(lat_0)} +lon_0={float(lon_0)}"
        name = f"Lambert azimuthal equal-area centered on longitude {float(lon_0):g}, latitude {float(lat_0):g}"
    else:
        raise ValueError(f"kind must be 'cylindrical' or 'laea', got {kind!r}")
    definition = pyproj.CRS.from_proj4(f"{projection} +ellps=WGS84 +units=m +no_defs").to_json_dict()
    definition["name"] = name
    return pyproj.CRS.from_json_dict(definition)


def ellipsoid_parameters(crs: pyproj.CRS) -> str:
    """The PROJ parameters of the ellipsoid of *crs*; a sphere has a radius only."""
    ellipsoid = crs.ellipsoid
    if ellipsoid is None:
        raise ValueError(f"{crs.name!r} has no ellipsoid")
    flattening = ellipsoid.inverse_flattening
    return f"+a={ellipsoid.semi_major_metre!r}" + (f" +rf={flattening!r}" if flattening else "")


def _unit_vectors(lon: NDArray, lat: NDArray) -> NDArray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _farthest_angle(geometries: NDArray, lon_0: float, lat_0: float) -> float:
    """Largest angle in degrees between a vertex, in longitude and latitude, and the point ``(lon_0, lat_0)``."""
    lon, lat = shapely.get_coordinates(geometries).T
    if not len(lon):
        return 0.0
    center = _unit_vectors(np.array([lon_0]), np.array([lat_0]))[0]
    return float(np.degrees(np.arccos(np.clip(_unit_vectors(lon, lat) @ center, -1.0, 1.0).min())))


def _central_point(geometries: NDArray) -> tuple[float, float]:
    """Longitude and latitude of the area centroid on the sphere of geometries in longitude and latitude."""
    mean = _mean_direction(geometries)
    return (0.0, 0.0) if mean is None else _direction_point(mean)


def _direction_point(vector: NDArray) -> tuple[float, float]:
    """Longitude and latitude of the direction of *vector*."""
    x, y, z = vector
    return float(np.degrees(np.arctan2(y, x))), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def _mean_direction(geometries: NDArray) -> NDArray | None:
    """The mean of the unit vectors over the area of geometries in longitude and latitude; None without geometries.

    Its length is close to 1 for a small region and 0 for regions that balance each other around the sphere. It does
    not depend on where the vertices are along an edge. Without any area, it is the mean over the parts.
    """
    parts = shapely.get_parts(geometries[~(shapely.is_missing(geometries) | shapely.is_empty(geometries))])
    parts = parts[~shapely.is_empty(parts)]
    if not len(parts):
        return None
    moments, areas = _area_moments(parts)
    if areas.sum() > 0:
        return moments.sum(axis=0) / areas.sum()
    points = shapely.get_coordinates(shapely.centroid(parts))
    return _unit_vectors(points[:, 0], points[:, 1]).mean(axis=0)


def _area_moments(parts: NDArray) -> tuple[NDArray, NDArray]:
    """For every part the integral of the unit vector over its area, and its area in steradians.

    An edge is what :func:`~carto_flow._map.read.read` reads it as: a straight line in longitude and latitude up to
    1 degree, and the shortest path between its end points beyond that. For great-circle arcs the integral is half the
    sum of the angle of each arc times the unit normal of its plane, so points added along an edge do not change it.
    Parts that are not polygons have neither area nor integral.
    """
    moments, areas = np.zeros((len(parts), 3)), np.zeros(len(parts))
    for i, part in enumerate(parts):
        if not isinstance(part, Polygon):
            continue
        for k, ring in enumerate((part.exterior, *part.interiors)):
            lon, lat = _along_edges(shapely.get_coordinates(ring))
            step = np.diff(lon)
            step = np.where(np.abs(step) > 180.0, step - 360.0 * np.sign(step), step)
            x = np.concatenate([[0.0], np.cumsum(np.radians(step))])
            y = np.sin(np.radians(lat))
            drawn = -float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2.0))  # positive for a counterclockwise ring
            vectors = _unit_vectors(lon, lat)
            normals = np.cross(vectors[:-1], vectors[1:])
            sines = np.linalg.norm(normals, axis=1)
            angles = np.arctan2(sines, np.sum(vectors[:-1] * vectors[1:], axis=1))
            moment = (normals * (angles / np.where(sines > 0, sines, 1.0))[:, None]).sum(axis=0) / 2.0
            sign = np.sign(drawn) * (1.0 if k == 0 else -1.0)
            moments[i] += sign * moment
            areas[i] += sign * drawn
    return moments, areas


def _along_edges(points: NDArray) -> tuple[NDArray, NDArray]:
    """Longitudes and latitudes of a ring with points added along its edges, for arcs that follow the edges.

    Edges that :func:`~carto_flow._map.read.read` keeps as given (see :func:`~carto_flow._map.sphere.pieces`) are
    straight in longitude and latitude, so they get points :data:`_ARC` degrees apart; so does an edge of a full turn of longitude, which has no length there and runs along its parallel.
    """
    from .._map import sphere as surface  # imported here, as _map imports this module

    step = np.diff(points, axis=0)
    across = (np.abs(step[:, 0]) > 180.0) & (np.abs(step[:, 0]) < 360.0 - _SEAM_SNAP)  # across the antimeridian
    step[across, 0] -= 360.0 * np.sign(step[across, 0])
    vectors = surface.from_lonlat(points)
    short = surface.pieces(surface.length(vectors[:-1], vectors[1:])) == 1
    pieces = np.where(short, np.ceil(np.abs(step).max(axis=1) / _ARC), 1.0).astype(int).clip(1)
    edge = np.repeat(np.arange(len(step)), pieces)
    share = (np.arange(len(edge)) - np.repeat(np.cumsum(pieces) - pieces, pieces)) / pieces[edge]
    lon, lat = np.vstack([points[edge] + share[:, None] * step[edge], points[-1:]]).T
    return lon, lat


def _central_points_inside(regions: NDArray) -> NDArray:
    """For every region in longitude and latitude its area centroid on the sphere, or, where that lies outside the
    region, :func:`~carto_flow.geo_utils.interior.interior_point` of its largest part; ``(n, 2)``.
    """
    out = np.zeros((len(regions), 2))
    for i, region in enumerate(regions):
        parts = shapely.get_parts(region)
        moments, areas = _area_moments(parts)
        if areas.sum() > 0:
            lon, lat = _direction_point(moments.sum(axis=0))
            turns = shapely.points([(lon + turn, lat) for turn in (0.0, -360.0, 360.0)])
            inside = np.flatnonzero(shapely.contains(region, turns))
            if len(inside):
                out[i] = shapely.get_coordinates(turns[inside[0]])[0]
                continue
            parts = parts[[np.argmax(areas >= (1.0 - 1e-9) * areas.max())]]
        point = interior_point(parts[0])
        out[i] = point.x, point.y
    return out


def _map_edge(crs: pyproj.CRS) -> float | None:
    """The longitude of the left and right edge of the map of *crs*, if that is a meridian other than 180."""
    from .view import _central_meridian  # view imports this module

    if not crs.is_projected:
        return None
    central = _central_meridian(crs)
    geographic = crs.geodetic_crs
    if central is None or central % 360.0 == 0.0 or geographic is None or geographic.axis_info[0].unit_name != "degree":
        return None
    return (central + 360.0) % 360.0 - 180.0


def _from_edge(lon: NDArray, edge: float) -> NDArray:
    """Degrees from the meridian *edge*, in [-180, 180)."""
    return (lon - edge + 180.0) % 360.0 - 180.0


def _along_map_edge(
    geometries: NDArray, crs: pyproj.CRS, edge: float, longest: float = DEFAULT_DENSIFY
) -> tuple[NDArray, NDArray]:
    """Polygons with the edges that run along the edge of the map following it, the same on both of its sides.

    The edge of the map is the meridian *edge*, a curve on most maps, so that the straight segments along its two sides
    do not show the same places. A vertex within 1 m of it is put on it, at the latitude of any other vertex within
    1 m. An edge with both ends on one side gets points along the meridian, among them the latitudes of all vertices on
    either side. No step along the meridian is longer than *longest* meters in the plane, so that none is split later
    on its straight line.

    Returns the polygons and the sorted latitudes of the points on the edge, for :func:`_snap_to_edge`.
    """
    nothing = np.zeros(0)
    xy = shapely.get_coordinates(geometries)
    if not len(xy):
        return geometries, nothing
    lon, lat = _Inverse(crs).lonlat_as_read(xy).T
    with np.errstate(invalid="ignore"):
        near = np.flatnonzero(np.abs(_from_edge(lon, edge)) < 1.0)
    if not len(near):
        return geometries, nothing
    forward = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
    unit = crs.axis_info[0].unit_conversion_factor

    def place(side: int, latitude: NDArray) -> NDArray:
        """Positions on the side of the map that begins (1) or ends (-1) at the edge."""
        longitude = np.full(len(latitude), edge + side * _EDGE_SIDE)
        # pyproj converts a single point through a scalar
        x, y = forward.transform(
            np.resize(longitude, max(len(longitude), 2)), np.resize(latitude, max(len(latitude), 2))
        )
        return np.column_stack([x, y])[: len(latitude)]

    found, distance = [], []
    for side in (1, -1):
        # the latitude of the nearest point of the edge; some inverses are off by about a meter
        at = np.clip(lat[near], -90.0, 90.0)
        for _ in range(3):
            here = place(side, at)
            ahead = np.where(at > 0, -1e-5, 1e-5)
            tangent = place(side, at + ahead) - here
            length = (tangent**2).sum(axis=1)
            along = ((xy[near] - here) * tangent).sum(axis=1)
            at = np.clip(at + ahead * np.divide(along, length, out=np.zeros_like(along), where=length > 0), -90, 90)
        # Robinson is off by about a meter next to the latitudes of its table, which are round numbers
        tried = np.stack([at, np.round(at, 4)])
        off = np.stack([np.hypot(*(place(side, t) - xy[near]).T) for t in tried]) * unit
        best = np.argmin(off, axis=0)
        found.append(tried[best, np.arange(len(near))])
        distance.append(off.min(axis=0))
    within = np.stack(distance) <= _EDGE_DISTANCE
    on = np.flatnonzero(within.any(axis=0))
    if not len(on):
        return geometries, nothing
    exact = np.where(within[0], found[0], found[1])[on]
    latitudes = np.sort(exact)
    latitudes = latitudes[np.diff(latitudes, prepend=-np.inf) > _EDGE_LATITUDE]
    on_edge = {}  # position -> (side, latitude); side 0 where both sides are one point, as at a pole
    for i, at in zip(on.tolist(), exact.tolist(), strict=True):
        side = 0 if within[:, i].all() else (1 if within[0, i] else -1)
        here = latitudes[max(np.searchsorted(latitudes, at, side="right") - 1, 0)]
        on_edge[xy[near[i], 0], xy[near[i], 1]] = (side, float(here))
    used = [latitudes]

    def ring(sequence: NDArray) -> NDArray:
        ends = [on_edge.get((x, y)) for x, y in sequence]
        if not any(ends):
            return sequence
        out: list[NDArray] = []
        for k, (point, here) in enumerate(zip(sequence, ends, strict=True)):
            out.append(point if here is None or here[0] == 0 else place(here[0], np.array([here[1]]))[0])
            there = ends[k + 1] if k + 1 < len(sequence) else None
            if here is None or there is None or here[0] * there[0] < 0 or (here[0] == 0 and there[0] == 0):
                continue
            side = here[0] or there[0]
            low, high = sorted((here[1], there[1]))
            if high - low <= _EDGE_LATITUDE:
                continue
            others = latitudes[(latitudes > low) & (latitudes < high)]
            step = _EDGE_STEP
            while True:
                # multiples of the step, so that both sides of the edge get the same latitudes
                steps = step * np.arange(np.floor(low / step) + 1, np.ceil(high / step))
                steps = steps[(steps - low > _EDGE_LATITUDE) & (high - steps > _EDGE_LATITUDE)]
                steps = steps[~(np.abs(steps[:, None] - others[None, :]) <= _EDGE_LATITUDE).any(axis=1)]
                between = np.sort(np.concatenate([steps, others]))
                positions = place(side, np.concatenate([[low], between, [high]]))
                if np.hypot(*np.diff(positions, axis=0).T).max() * unit <= longest:
                    break
                step /= 2.0
            used.append(steps)
            if len(between):
                out += list(positions[1:-1] if here[1] < there[1] else positions[-2:0:-1])
        return np.asarray(out)

    out = geometries.copy()
    for i, geometry in enumerate(geometries):
        if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.area == 0:
            continue
        parts = [
            Polygon(
                ring(shapely.get_coordinates(p.exterior)),
                [ring(shapely.get_coordinates(hole)) for hole in p.interiors],
            )
            for p in _polygons(geometry)
        ]
        out[i] = MultiPolygon(parts) if isinstance(geometry, MultiPolygon) else parts[0]
    return out, np.unique(np.concatenate(used))


def _snap_to_edge(lonlat: NDArray, edge: float, latitudes: NDArray) -> NDArray:
    """*lonlat* with the points of :func:`_along_map_edge` exactly on the meridian *edge*, at its *latitudes*."""
    out = np.array(lonlat, dtype=float)
    if not len(latitudes):
        return out
    cosine = np.cos(np.radians(out[:, 1]))
    off = np.abs(_from_edge(out[:, 0], edge))
    # near a pole, where every longitude is close, only the longitude itself tells
    on = np.flatnonzero((off * cosine <= _EDGE_SNAP) & (off <= 100.0 * _EDGE_SNAP))
    above = np.clip(np.searchsorted(latitudes, out[on, 1]), 1, max(len(latitudes) - 1, 1))
    above = np.minimum(above, len(latitudes) - 1)
    below = np.maximum(above - 1, 0)
    closer = np.abs(latitudes[below] - out[on, 1]) < np.abs(latitudes[above] - out[on, 1])
    nearest = latitudes[np.where(closer, below, above)]
    known = np.abs(nearest - out[on, 1]) <= _EDGE_SNAP
    out[on[known], 0] = edge
    out[on[known], 1] = nearest[known]
    return out


def _join_at_edge(geometry: BaseGeometry | None, edge: float, latitudes: NDArray) -> BaseGeometry | None:
    """A polygon in longitude and latitude with the parts that meet along the meridian *edge* made one."""
    if not isinstance(geometry, MultiPolygon):
        return geometry
    xy = shapely.get_coordinates(geometry)
    snapped = _snap_to_edge(xy, edge, latitudes)
    if not (snapped[:, 0] == edge).any():
        return geometry
    parts = shapely.get_parts(shapely.set_coordinates(np.array([geometry], dtype=object), snapped)[0])
    joined = shapely.union_all(shapely.make_valid(parts, method="structure", keep_collapsed=False))
    return shapely.orient_polygons(joined)


def to_lonlat(data: Any, crs: Any = None, *, densify: float | None = DEFAULT_DENSIFY, split: bool = True) -> Any:
    """Convert projected geometries to longitude and latitude, keeping their areas.

    A straight edge in a projection is a curve on the earth. Vertices are added along the edges in the plane before
    the conversion, so that the converted polygon covers the same part of the earth.

    On a map whose edge is a meridian other than 180, as a map centered on the Pacific, *split* and *densify* also
    join the parts of a polygon that meet at the edge: a vertex within 1 m of the edge is on it, and an edge between two
    such vertices on one side follows the meridian. An edge between two vertices on
    the same pole gets none where the projection draws the pole as a curve, as a conic projection does: it runs along
    the pole.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries, geometry or sequence of geometries
        Geometries in a projected coordinate system.
    crs : any, optional
        The coordinate system of *data*; anything :meth:`pyproj.CRS.from_user_input` accepts. Taken from *data* when
        it has one.
    densify : float or None, default 25000
        Longest edge in meters before the conversion; None adds no vertices.
    split : bool, default True
        With True, polygons that cross the antimeridian are split there and all longitudes are in [-180, 180]. With
        False, each polygon stays in one piece and its longitudes continue beyond ±180. A polygon that contains a
        pole is closed along the pole in both cases.

    Returns
    -------
    GeoDataFrame, GeoSeries, geometry or array of geometries
        Matches the type of *data* (a sequence gives an array). The coordinate system is the geographic system of the
        input projection.

    Raises
    ------
    ValueError
        If the coordinate system is missing or not projected, or a vertex lies outside the area that the projection
        covers. Also, unless *densify* is None, if a vertex is on a pole that the projection puts at infinity, as the
        south pole in a north polar stereographic or a Mercator projection.
    """
    source, geometries, crs = _unpack(data, crs)
    if crs is None:
        raise ValueError("the coordinate system is unknown; pass crs")
    if not crs.is_projected:
        raise ValueError(f"to_lonlat needs a projected coordinate system, got {crs.name!r}")
    if densify is not None and not densify > 0:
        raise ValueError(f"densify must be positive or None, got {densify!r}")

    inverse = _Inverse(crs)
    meridian = None
    multi = [isinstance(g, MultiPolygon) for g in geometries]
    labels = list(source.index) if hasattr(source, "crs") else list(range(len(geometries)))
    if densify is not None:
        xy, row = shapely.get_coordinates(geometries, return_index=True)
        inverse.check_finite_poles(xy, np.asarray(labels, dtype=object)[row])
        # A polygon collapsed to a point (a region of value zero) has no edges to add vertices to.
        edges = ~((shapely.area(geometries) == 0) & (shapely.length(geometries) == 0))
        geometries = geometries.copy()
        meridian = _map_edge(crs) if split else None
        if meridian is not None:
            geometries, latitudes = _along_map_edge(geometries, crs, meridian, densify)
        longest = densify / crs.axis_info[0].unit_conversion_factor
        geometries[edges] = segmentize_exact_array(geometries[edges], longest, inverse.along_pole)
    # GeoDataFrame and GeoSeries rows are named by their index label, other input by position.
    result = np.empty(len(geometries), dtype=object)
    outside = []
    for i, geometry in enumerate(geometries):
        try:
            result[i] = _convert(geometry, inverse, split)
        except _OutsideDomain:
            outside.append(labels[i])
            continue
        # Densification turns a MultiPolygon of one part into a Polygon.
        if multi[i] and isinstance(result[i], Polygon):
            result[i] = MultiPolygon([result[i]])
    if outside:
        raise _OutsideProjection(
            f"{len(outside)} row(s) have vertices outside the area that the projection {crs.name!r} covers, so these "
            f"have no longitude and latitude: {outside[:10]!r}"
        )

    # Holes wind against their outer ring; matplotlib and GeoJSON need this.
    result[:] = shapely.orient_polygons(result)
    if meridian is not None:
        for i, geometry in enumerate(result):
            result[i] = _join_at_edge(geometry, meridian, latitudes)
            if multi[i] and isinstance(result[i], Polygon):
                result[i] = MultiPolygon([result[i]])

    geographic = crs.geodetic_crs
    if hasattr(source, "set_geometry"):  # GeoDataFrame
        out = source.copy()
        column = source.geometry.name
        out[column] = type(source.geometry)(result, index=source.index, crs=geographic)
        return out.set_geometry(column)
    if hasattr(source, "crs"):  # GeoSeries
        return type(source)(result, index=source.index, crs=geographic, name=source.name)
    if isinstance(source, BaseGeometry):
        return result[0]
    return result


def geodesic_area(data: Any, crs: Any = None, *, densify: float | None = DEFAULT_DENSIFY) -> NDArray[np.float64]:
    """Areas on the ellipsoid, in square meters.

    A region may cover more than half of the earth, such as an ocean with holes: the ring as drawn in longitude and
    latitude says which side of it is meant.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries, geometry or sequence of geometries
        Polygons in longitude and latitude, where consecutive vertices are joined by geodesics, or in a projected
        coordinate system, where the edges are straight in the plane.
    crs : any, optional
        The coordinate system of *data*. Taken from *data* when it has one; WGS 84 longitude and latitude otherwise.
    densify : float or None, default 25000
        For projected input, the longest edge in meters before the conversion; see :func:`to_lonlat`.

    Returns
    -------
    numpy.ndarray
        One area per geometry; 0 for points, lines, empty and missing geometries.
    """
    _, geometries, crs = _unpack(data, crs)
    if crs is None:
        crs = pyproj.CRS.from_epsg(4326)
    elif crs.is_projected:
        geometries = to_lonlat(geometries, crs, densify=densify, split=False)
    geod = crs.get_geod()

    earth = _ellipsoid_area(geod)

    def ring_area(ring: Any) -> float:
        lon, lat = shapely.get_coordinates(ring).T
        # pyproj gives the smaller of the two areas that the ring separates; the ring as drawn in longitude and
        # latitude says which of the two is meant
        area = abs(geod.polygon_area_perimeter(lon, lat)[0])
        return earth - area if _drawn_share(lon, lat) > 0.5 else area

    areas = np.zeros(len(geometries))
    for i, geometry in enumerate(geometries):
        for polygon in _polygons(geometry):
            areas[i] += ring_area(polygon.exterior) - sum(ring_area(ring) for ring in polygon.interiors)
    return areas


def _ellipsoid_area(geod: pyproj.Geod) -> float:
    """Surface area of the ellipsoid of *geod* in square meters."""
    e = np.sqrt(geod.es)
    stretch = np.arctanh(e) / e if e > 0 else 1.0
    return float(2.0 * np.pi * geod.a**2 * (1.0 + (1.0 - geod.es) * stretch))


def _check_hemisphere(frame: Any) -> None:
    """Reject regions that cover more than half the earth: no projection centered on them holds them."""
    areas = geodesic_area(frame)
    half = _ellipsoid_area(frame.crs.get_geod()) / 2.0
    large = frame.index[areas > half].tolist()
    if large:
        raise ValueError(
            f"projection='sphere': rows {large[:10]!r} cover more than half of the earth, which no projection centered "
            "on a region can hold. Split these regions into smaller ones, or compute in a projection of the whole "
            "earth, for example projection=equal_area_crs()."
        )


def _drawn_share(lon: NDArray, lat: NDArray) -> float:
    """Share of the sphere inside a ring as drawn in longitude and latitude; 0 for a ring that does not close there.

    An edge that spans more than 180 degrees of longitude goes across the antimeridian, except along a pole, where it
    closes a region around the pole.
    """
    step = np.diff(lon)
    pole = np.abs(lat) > 90.0 - 1e-9
    wraps = (np.abs(step) > 180.0) & ~(pole[1:] & pole[:-1])
    x = lon[0] + np.concatenate([[0.0], np.cumsum(step - np.where(wraps, 360.0 * np.sign(step), 0.0))])
    if abs(x[-1] - x[0]) > 180.0:
        return 0.0
    y = np.sin(np.radians(lat))
    return float(abs(np.sum(np.diff(np.radians(x)) * (y[1:] + y[:-1]) / 2.0)) / (4.0 * np.pi))


@dataclass(frozen=True)
class AreaCheck:
    """Areas of a result on the ellipsoid compared with their targets.

    Attributes
    ----------
    area : numpy.ndarray
        Geodesic area of each region, in square meters.
    target : numpy.ndarray
        Target area of each region, in square meters.
    log2_error : numpy.ndarray
        ``log2(area / target)`` per region; 0 where both are 0, infinite where one of them is 0.
    mean_error_pct, max_error_pct : float
        Mean and maximum of ``(2**abs(log2_error) - 1) * 100``.
    """

    area: NDArray[np.float64]
    target: NDArray[np.float64]
    log2_error: NDArray[np.float64]
    mean_error_pct: float
    max_error_pct: float


def check_geodesic_areas(
    data: Any, target_areas: ArrayLike, crs: Any = None, *, densify: float | None = DEFAULT_DENSIFY
) -> AreaCheck:
    """Compare the areas of regions on the ellipsoid with target areas.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries or sequence of geometries
        The regions; see :func:`geodesic_area`.
    target_areas : array-like
        Target area of each region in square meters, for example each region's share of the value times the total
        geodesic area of the input regions.
    crs : any, optional
        The coordinate system of *data*, when it has none.
    densify : float or None, default 25000
        See :func:`geodesic_area`.

    Returns
    -------
    AreaCheck
    """
    target = np.asarray(target_areas, dtype=float)
    area = geodesic_area(data, crs, densify=densify)
    if target.shape != area.shape:
        raise ValueError(f"target_areas has shape {target.shape}, expected {area.shape}")
    if not (np.isfinite(target).all() and (target >= 0).all()):
        raise ValueError("target_areas must be finite and non-negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.log2(area / target)
    error[(area == 0) & (target == 0)] = 0.0
    percent = (2.0 ** np.abs(error) - 1.0) * 100.0
    return AreaCheck(area, target, error, float(percent.mean()), float(percent.max()))


def area_distortion(data: Any, crs: Any = None, *, samples: int = 200) -> float:
    """How much the ratio of true area to planar area varies across the geometries.

    The ratio is measured on small squares at a sample of the vertices. 0 means that planar areas are proportional to
    areas on the earth; 0.1 means that the ratio differs by 10 % between two places.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries or sequence of geometries
        Geometries in a projected coordinate system.
    crs : any, optional
        The coordinate system of *data*, when it has none.
    samples : int, default 200
        Largest number of places to measure.

    Returns
    -------
    float
        ``max(ratio) / min(ratio) - 1``; ``nan`` when the coordinate system is missing or not projected, or no place
        can be measured.
    """
    _, geometries, crs = _unpack(data, crs)
    if crs is None or not crs.is_projected:
        return float("nan")
    coordinates = shapely.get_coordinates(geometries)
    if len(coordinates) == 0:
        return float("nan")
    coordinates = coordinates[:: max(1, int(np.ceil(len(coordinates) / samples)))]

    half = 500.0 / crs.axis_info[0].unit_conversion_factor
    corners = coordinates[:, None, :] + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    transformer = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
    lon, lat = transformer.transform(corners[..., 0], corners[..., 1])
    geod = crs.get_geod()
    # Leave out squares that reach beyond the outline of the map or across the antimeridian.
    x, y = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True).transform(lon, lat)
    inside = (np.hypot(x - corners[..., 0], y - corners[..., 1]) <= half / 500.0).all(axis=1)
    ratios = np.array([abs(geod.polygon_area_perimeter(lon[i], lat[i])[0]) for i in np.flatnonzero(inside)])
    ratios = ratios[ratios > 0] / (2 * half) ** 2
    if len(ratios) == 0:
        return float("nan")
    return float(ratios.max() / ratios.min() - 1.0)


def _unpack(data: Any, crs: Any) -> tuple[Any, NDArray[np.object_], pyproj.CRS | None]:
    """The input object, its geometries as an array and its coordinate system."""
    if isinstance(data, BaseGeometry):
        geometries = np.array([data], dtype=object)
    elif hasattr(data, "geometry"):
        geometries = np.asarray(data.geometry.values, dtype=object)
    else:
        values: Sequence[Any] = getattr(data, "values", data)
        geometries = np.array(list(values), dtype=object)
    own = getattr(data, "crs", None)
    if own is not None:
        if crs is not None and pyproj.CRS.from_user_input(crs) != pyproj.CRS.from_user_input(own):
            raise ValueError("crs differs from the coordinate system of the data")
        crs = own
    return data, geometries, None if crs is None else pyproj.CRS.from_user_input(crs)


class _OutsideDomain(Exception):
    pass


class _OutsideProjection(ValueError):
    """Geometries reach beyond the area that their projection covers."""


class _Inverse:
    """Projected coordinates to longitude and latitude, rejecting points that the projection does not cover."""

    def __init__(self, crs: pyproj.CRS) -> None:
        self._inverse = pyproj.Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
        self._forward = pyproj.Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True)
        self._tolerance = 1.0 / crs.axis_info[0].unit_conversion_factor
        self._name = crs.name

    def __call__(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        lonlat, covered = self._solve(xy)
        if not covered.all():
            raise _OutsideDomain
        return lonlat

    def along_pole(self, a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which edges ``a[i] -> b[i]`` join two points of one pole of a projection that draws it as a curve.

        The straight line between them leaves the pole: its middle is not on it. The two points are less than 180
        degrees of longitude apart, so that the way along the pole is clear.
        """
        ends = np.concatenate([a, b])
        lonlat = self._solve(ends)[0]
        lon, lat = lonlat.reshape(2, len(a), 2).transpose(2, 0, 1)
        with np.errstate(invalid="ignore"):
            on = (np.abs(lat) > 90.0 - _POLE_TOLERANCE).all(axis=0) & (lat[0] * lat[1] > 0)
            on &= np.abs((lon[1] - lon[0] + 180.0) % 360.0 - 180.0) < 180.0 - _SEAM_SNAP
        rows = np.flatnonzero(on)
        if len(rows):
            middle, covered = self._solve(0.5 * (a[rows] + b[rows]))
            on[rows] = covered & (np.abs(middle[:, 1]) <= 90.0 - _POLE_TOLERANCE)
        return on

    def check_finite_poles(self, xy: NDArray, labels: NDArray) -> None:
        """Reject points on a pole that the projection puts at infinity: the edges to them cannot be followed.

        *labels* are the names of the rows of the points *xy* (N, 2). Points without finite coordinates count as on such
        a pole, where the projection has one.
        """
        x, y = self._forward.transform(np.zeros(2), np.array([-90.0 + _BY_THE_POLE, 90.0 - _BY_THE_POLE]))
        with np.errstate(invalid="ignore"):
            endless = ~(np.hypot(x, y) / self._tolerance <= _AT_INFINITY)
        if not endless.any() or not len(xy):
            return
        lat = self._solve(xy)[0][:, 1]
        bad = ~np.isfinite(xy).all(axis=1)
        for pole, sign in zip(endless, (-1.0, 1.0), strict=True):
            if pole:
                bad |= sign * lat >= 90.0 - _POLE_TOLERANCE
        if bad.any():
            rows = list(dict.fromkeys(labels[bad].tolist()))
            raise ValueError(
                f"rows {rows[:10]!r} reach a pole that the projection {self._name!r} puts at infinity, so their edges "
                "cannot be followed there. Pass the data as it was before the projection, in longitude and latitude."
            )

    def covers(self, xy: NDArray[np.float64]) -> NDArray[np.bool_]:
        """Which points (N, 2) lie in the area that the projection covers."""
        return self._solve(xy)[1]

    def _solve(self, xy: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Longitude and latitude of the points, and which of them the projection covers."""
        lon, lat = (np.array(v, dtype=float) for v in self._inverse.transform(xy[:, 0], xy[:, 1]))
        # A vertex on the outline of the map can fall outside it by rounding; try again 1 mm inwards.
        step = 1e-3 * self._tolerance
        for shift in ((-step, 0.0), (step, 0.0), (0.0, -step), (0.0, step)):
            bad = np.flatnonzero(~(np.isfinite(lon) & np.isfinite(lat)))
            if not len(bad):
                break
            lon[bad], lat[bad] = self._inverse.transform(xy[bad, 0] + shift[0], xy[bad, 1] + shift[1])
        finite = np.isfinite(lon) & np.isfinite(lat)
        # Points beyond the edge of the map can have an inverse that lies elsewhere. A point on the antimeridian
        # edge may come back on the opposite edge, so compare with both sides of it.
        off = ~finite
        off[finite] = ~self._returns(xy[finite], lon[finite], lat[finite])
        for nudge in (-1e-9, 1e-9):
            if off.any():
                off[off] = ~self._returns(xy[off], lon[off] + nudge, lat[off])
        # A vertex on the outline that rounding put just outside it, by less than 1 m: move it inwards.
        step = self._tolerance
        axes = ((-step, 0.0), (step, 0.0), (0.0, -step), (0.0, step))
        for shift in (*axes, (-step, -step), (step, -step), (-step, step), (step, step)):
            rows = np.flatnonzero(off)
            if not len(rows):
                break
            moved = xy[rows] + shift
            x, y = (np.array(v, dtype=float) for v in self._inverse.transform(moved[:, 0], moved[:, 1]))
            ok = np.isfinite(x) & np.isfinite(y)
            ok[ok] = self._returns(moved[ok], x[ok], y[ok])
            lon[rows[ok]], lat[rows[ok]], off[rows[ok]] = x[ok], y[ok], False
        return self._on_cuts(xy, np.column_stack([lon, lat])), ~off

    def lonlat_as_read(self, xy: NDArray[np.float64]) -> NDArray[np.float64]:
        """Longitude and latitude of the points as the reading of a map takes them.

        Every point that the inverse of the projection converts is taken as it comes; for the others, on the outline of
        the map, the point just inside it is taken. Points without a position are not finite.
        """
        # pyproj converts a single point through a scalar
        x, y = self._inverse.transform(*np.resize(xy, (max(len(xy), 2), 2)).T)
        lonlat = np.column_stack([x, y])[: len(xy)]
        bad = np.flatnonzero(~np.isfinite(lonlat).all(axis=1))
        if len(bad):
            found, covered = self._solve(xy[bad])
            lonlat[bad[covered]] = found[covered]
        return self._on_cuts(xy, lonlat)

    def _on_cuts(self, xy: NDArray[np.float64], lonlat: NDArray[np.float64]) -> NDArray[np.float64]:
        """*lonlat* with the points that are on a pole or on longitude 180 put exactly there."""
        for column, limit, distance in ((1, 90.0, _POLE_DISTANCE), (0, 180.0, _SEAM_DISTANCE)):
            with np.errstate(invalid="ignore"):
                beside = np.abs(np.abs(lonlat[:, column]) - limit)
                rows = np.flatnonzero((beside > 0) & (beside <= _CUT_DEGREES))
            if not len(rows):
                continue
            on = lonlat[rows].copy()
            on[:, column] = np.copysign(limit, on[:, column])
            x, y = self._forward.transform(*np.resize(on, (max(len(on), 2), 2)).T)
            off = np.hypot(x[: len(rows)] - xy[rows, 0], y[: len(rows)] - xy[rows, 1])
            here = off <= distance * self._tolerance
            lonlat[rows[here]] = on[here]
        return lonlat

    def _returns(self, xy: NDArray, lon: NDArray, lat: NDArray) -> NDArray[np.bool_]:
        x, y = self._forward.transform(lon, lat)
        return np.hypot(x - xy[:, 0], y - xy[:, 1]) <= self._tolerance


def _join(geometry: BaseGeometry | None) -> BaseGeometry | None:
    """*geometry* with the polygons that share an edge made one."""
    if geometry is None or geometry.is_empty or not isinstance(geometry, MultiPolygon):
        return geometry
    return shapely.union_all(geometry.geoms)


def wrap_longitudes(data: Any) -> Any:
    """*data* in longitude and latitude with longitudes in [-180, 180].

    Polygons are cut at longitude 180 when they reach beyond it, so that longitudes given from 0 to 360 give the same
    regions as longitudes from -180 to 180. Data within [-180, 180] is returned as it is.
    """
    low, _, high, _ = data.total_bounds
    if low >= -180.0 and high <= 180.0:
        return data
    out = data.copy()
    # parts that met at longitude 0 or 360 in the input are parts of one polygon again
    out["geometry"] = [_join(_convert(g, lambda c: c, True, poles=False)) for g in data.geometry.values]
    return out


def _polygons(geometry: BaseGeometry | None) -> list[Polygon]:
    """The polygons of a geometry."""
    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    return [p for part in getattr(geometry, "geoms", []) for p in _polygons(part)]


def _convert(
    geometry: BaseGeometry | None, inverse: Callable[[NDArray], NDArray], split: bool, poles: bool = True
) -> BaseGeometry | None:
    """*geometry* converted with *inverse*. With *poles*, a vertex on a pole is given the longitude of each edge."""
    if geometry is None or geometry.is_empty:
        return geometry
    # Points, lines and polygons without area (regions of value zero) are converted vertex by vertex.
    if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.area == 0:
        return shapely.transform(geometry, inverse)

    # Exteriors counter-clockwise, so that the interior is to the left of the ring.
    parts = [_convert_polygon(p, inverse, split, poles) for p in _polygons(shapely.orient_polygons(geometry))]
    polygons = [p for part in parts for p in part]
    if len(polygons) == 1 and isinstance(geometry, Polygon):
        return polygons[0]
    return MultiPolygon(polygons)


def _convert_polygon(
    polygon: Polygon, inverse: Callable[[NDArray], NDArray], split: bool, poles: bool = True
) -> list[Polygon]:
    exterior = _ring(*_lonlat_ring(shapely.get_coordinates(polygon.exterior), inverse, poles))
    # Holes are clockwise; reversed, they enclose their area counter-clockwise as _ring requires.
    holes = [_ring(*_lonlat_ring(shapely.get_coordinates(ring)[::-1], inverse, poles)) for ring in polygon.interiors]
    # Put each hole in the same turn of the globe as the exterior.
    middle = exterior[:, 0].mean()
    for hole in holes:
        hole[:, 0] += 360.0 * np.round((middle - hole[:, 0].mean()) / 360.0)

    crosses = any((np.abs(ring[:, 0]) > 180.0).any() for ring in [exterior, *holes])
    around = [np.ptp(hole[:, 0]) >= 360.0 - 1e-6 for hole in holes]
    if not split and any(around):
        # A hole around a pole runs through all longitudes, like the exterior, so the two cannot be rings of one
        # polygon: subtract it, with its copies one turn to either side, which cover the longitudes of the exterior.
        cut = [
            shapely.make_valid(Polygon(hole + np.array([turn, 0.0])))
            for hole, winds in zip(holes, around, strict=True)
            for turn in ((-360.0, 0.0, 360.0) if winds else (0.0,))
        ]
        return _polygons(shapely.difference(shapely.make_valid(Polygon(exterior)), shapely.union_all(cut)))
    if not (split and crosses):
        out = Polygon(exterior, holes)
        if out.is_valid:
            return [out]
        if not holes:
            return _polygons(shapely.make_valid(out))
        # A hole that shares an edge with the exterior, as along a pole, is subtracted.
        cut = shapely.union_all([shapely.make_valid(Polygon(hole)) for hole in holes])
        return _polygons(shapely.difference(shapely.make_valid(Polygon(exterior)), cut))

    area = _wrap(exterior)
    if holes:
        area = shapely.difference(area, shapely.union_all([_wrap(hole) for hole in holes]))
    return _polygons(area)


def _gap(a: float, b: float) -> float:
    """Distance between two longitudes in degrees, around the globe."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _lonlat_ring(
    xy: NDArray[np.float64], inverse: Callable[[NDArray], NDArray], poles: bool
) -> tuple[NDArray[np.float64], NDArray[np.bool_] | None]:
    """Longitude and latitude of a closed ring, with a vertex on a pole turned into two where needed.

    Where a projection maps a point to a pole, the longitude of that point is arbitrary: the longitude along an edge
    that ends at the pole is that of the points of the edge close to it. A vertex on a pole becomes an arrival vertex
    and a departure vertex, one for each edge. Vertices on a pole with different longitudes, as on a pole that a
    projection draws as a line, have their own longitudes and are kept. Returns the ring and, for each of its edges,
    whether it joins an arrival and a departure vertex; None when the ring is not changed.
    """
    lonlat = inverse(xy)
    if not poles:
        return lonlat, None
    n = len(xy) - 1
    on_pole = np.abs(lonlat[:n, 1]) > 90.0 - _POLE_TOLERANCE
    if not on_pole.any():
        return lonlat, None
    # an inverse can put the pole beside itself, by centimeters in an oblique projection; as it gives them
    given = lonlat.copy()
    at_pole = np.abs(lonlat[:, 1]) > 90.0 - _POLE_TOLERANCE
    lonlat[at_pole, 1] = np.copysign(90.0, lonlat[at_pole, 1])
    if on_pole.all():
        return lonlat, None

    # Runs of consecutive vertices on a pole, with the longitude that all of them have.
    runs = []
    for start in np.flatnonzero(on_pole & ~np.roll(on_pole, 1)):
        stop = start
        while on_pole[(stop + 1) % n]:
            stop += 1
        run = np.arange(start, stop + 1) % n
        if (np.abs(lonlat[run, 0] - lonlat[start, 0]) <= _POLE_SNAP).all():
            runs.append(run)
    if not runs:
        return lonlat, None

    # The points of the edges next to each run that are close to the pole. A single point comes back from pyproj as a
    # scalar, so there are always two.
    vertex = np.array([run[0] for run in runs] + [run[-1] for run in runs])
    neighbor = np.array([(run[0] - 1) % n for run in runs] + [(run[-1] + 1) % n for run in runs])
    share = np.where(np.abs(given[vertex, 1]) == 90.0, _POLE_PROBE, _INEXACT_POLE_PROBE)
    points = xy[vertex] + share[:, None] * (xy[neighbor] - xy[vertex])
    probed = inverse(np.tile(points, (2, 1)))[: len(points), 0]
    arrive, leave = probed[: len(runs)], probed[len(runs) :]

    split = {}
    for run, a, b in zip(runs, arrive, leave, strict=True):
        own = lonlat[run[0], 0]
        if np.isfinite(a) and np.isfinite(b) and (_gap(a, own) > _POLE_SNAP or _gap(b, own) > _POLE_SNAP):
            split[int(run[0])] = (run, float(a), float(b))
    if not split:
        return lonlat, None

    skip = {int(i) for run, _, _ in split.values() for i in run[1:]}
    vertices: list[NDArray[np.float64]] = []
    along: list[bool] = []
    for i in range(n):
        if i in skip:
            continue
        if i in split:
            _, a, b = split[i]
            vertices += [np.array([a, lonlat[i, 1]]), np.array([b, lonlat[i, 1]])]
            along += [True, False]
        else:
            vertices.append(lonlat[i])
            along.append(False)
    ring = np.array([*vertices, vertices[0]])
    return ring, np.array(along)


def _ring(lonlat: NDArray[np.float64], at_pole: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
    """A ring with continuous longitudes, closed along a pole if it goes around that pole.

    *at_pole* marks the edges that turn at a pole (see :func:`_lonlat_ring`); there the longitude changes by the
    angle of the ring at the pole, which is not decided by the shortest way round.
    """
    lon = np.unwrap(lonlat[:, 0], period=360.0)
    lat = lonlat[:, 1]
    if at_pole is not None and at_pole.any():
        edges = np.flatnonzero(at_pole)
        south = lat[edges] < 0
        # The enclosed side is to the left: at the north pole the ring turns west, at the south pole east.
        raw = lonlat[edges + 1, 0] - lonlat[edges, 0]
        angle = np.where(south, raw % 360.0, -((-raw) % 360.0))
        # Edges that arrive and leave along the same meridian turn by 0 or by a full turn, which the rest of the ring
        # decides: it closes.
        flat = np.abs(angle) < _SEAM_SNAP
        shift = np.zeros(len(lon))
        shift[edges + 1] = np.where(flat, 0.0, angle - (lon[edges + 1] - lon[edges]))
        lon = lon + np.cumsum(shift)
        if flat.any():
            first = edges[np.argmax(flat)]
            full = 360.0 * np.round((lon[-1] - lon[0]) / 360.0)
            lon[first + 1 :] -= full
    turn = lon[-1] - lon[0]
    if abs(turn) < 180.0:
        lon[-1] = lon[0]
    else:
        # Counter-clockwise and heading east, the enclosed side is north; heading west, south.
        pole = 90.0 if turn > 0 else -90.0
        back = np.linspace(lon[-1], lon[0], 361)
        lon = np.concatenate([lon, back, lon[:1]])
        lat = np.concatenate([lat, np.full(len(back), pole), lat[:1]])
    # Start in [-180, 180).
    lon -= 360.0 * np.floor((lon.min() + 180.0 + _SEAM_SNAP) / 360.0)
    seam = 180.0 + 360.0 * np.round((lon - 180.0) / 360.0)
    return np.column_stack([np.where(np.abs(lon - seam) < _SEAM_SNAP, seam, lon), lat])


def _wrap(ring: NDArray[np.float64]) -> BaseGeometry:
    """The area enclosed by a ring with continuous longitudes, cut at the antimeridian and moved to [-180, 180]."""
    area = shapely.make_valid(Polygon(ring))
    low, _, high, _ = area.bounds
    pieces: list[Polygon] = []
    for turn in range(int(np.floor((low + 180.0) / 360.0)), int(np.ceil((high - 180.0) / 360.0)) + 1):
        offset = 360.0 * turn
        piece = shapely.intersection(area, shapely.box(offset - 180.0, -90.0, offset + 180.0, 90.0))
        pieces += [shapely.transform(p, lambda c, o=offset: c - [o, 0.0]) for p in _polygons(piece)]
    return shapely.union_all(pieces)
