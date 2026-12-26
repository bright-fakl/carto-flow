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
from itertools import pairwise
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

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
        its area on the earth. Where two edges of a polygon that is valid in *data* would cross as straight lines of the
        projection, points are added on them first, along the shortest paths for longitude and latitude and along the
        straight lines of a projected input.
        """
        if data is None or self.crs is None or not self.reprojected:
            return data
        if data.crs is None:
            data = data.set_crs(self.input_crs)
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return data.to_crs(self.crs)
        out = self._forward_polygons(data)
        given = np.asarray(data.geometry.values, dtype=object)
        crossed = ~shapely.is_valid(out.geometry.values) & shapely.is_valid(given)
        if not crossed.any():
            return out
        pointed = _points_where_crossing(given, np.flatnonzero(crossed), data.crs, self.crs)
        return out if pointed is None else self._forward_polygons(_with_geometries(data, pointed))

    def _forward_polygons(self, data: Any) -> Any:
        """*data* in the coordinates of the computation, with points added along long edges."""
        assert self.crs is not None  # noqa: S101
        out = _to_crs_joined(data, self.crs) if data.crs.is_geographic else data.to_crs(self.crs)
        geometries = np.asarray(out.geometry.values, dtype=object).copy()
        # a polygon collapsed to a point has no edges
        edges = ~((shapely.area(geometries) == 0) & (shapely.length(geometries) == 0))
        edges &= ~shapely.is_missing(geometries)
        unit = self.crs.axis_info[0].unit_conversion_factor
        geometries[edges] = _densify(geometries[edges], DEFAULT_DENSIFY / unit)
        return _with_geometries(out, geometries)

    def backward(self, data: Any) -> Any:
        """A GeoDataFrame or GeoSeries in the coordinates of the computation, in the coordinate system of the input.

        Polygons are split at longitude 180 where the input system is longitude and latitude.

        Raises
        ------
        ValueError
            If polygons reach beyond the outline of the map of the computation, so that they have no coordinates in
            the input system.
        """
        if data is None or self.input_crs is None:
            return data
        if self.sphere:  # the sphere methods return longitude and latitude
            return data if self.input_crs.is_geographic else data.to_crs(self.input_crs)
        if not self.reprojected:
            return data
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return data.to_crs(self.input_crs)
        try:
            return to_lonlat(data, densify=None).to_crs(self.input_crs)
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


#: Doublings of the pieces of an edge that crosses another one, at most.
_REFINEMENTS = 10


def _points_where_crossing(geometries: NDArray, rows: NDArray, source: Any, target: Any) -> NDArray | None:
    """*geometries* with points on the edges of *rows* that cross each other as straight lines in *target*.

    Every polygon that has such an edge gets the same points, so neighbors keep sharing it. A row whose edges cross
    with any number of points keeps its edges. None if no edge gets a point.
    """
    from .._map import plane, sphere

    source = pyproj.CRS(source)
    transformer = pyproj.Transformer.from_crs(source, target, always_xy=True)
    pieces: dict[tuple, int] = {}

    def cut(xy: NDArray) -> tuple[NDArray, list]:
        """A closed ring with the pieces of its edges, and for every segment the edge it belongs to."""
        out, edges = [], []
        for a, b in zip(map(tuple, xy[:-1].tolist()), map(tuple, xy[1:].tolist()), strict=True):
            key = (min(a, b), max(a, b))
            count = pieces.get(key, 1)
            out.append(np.array([a]))
            if count > 1:
                # from the same end in both directions, so that both sides of a border get the same points
                low, high = np.array(key[0]), np.array(key[1])
                t = np.arange(1, count) / count
                if source.is_geographic:
                    ends = sphere.from_lonlat(np.array(key))
                    inner = sphere.to_lonlat(
                        sphere.interpolate(np.tile(ends[0], (len(t), 1)), np.tile(ends[1], (len(t), 1)), t)
                    )
                    inner[:, 0] += 360.0 * np.round((low[0] - inner[:, 0]) / 360.0)
                else:
                    inner = low + t[:, None] * (high - low)
                out.append(inner if a == key[0] else inner[::-1])
            edges += [key] * count
        return np.vstack([*out, xy[-1:]]), edges

    for row in rows.tolist():
        rings = [shapely.get_coordinates(ring) for ring in shapely.get_rings(shapely.get_parts(geometries[row]))]
        changed: set = set()
        for _ in range(_REFINEMENTS):
            drawn = [cut(xy) for xy in rings]
            begin = np.vstack([xy[:-1] for xy, _ in drawn])
            end = np.vstack([xy[1:] for xy, _ in drawn])
            edges = [edge for _, of_ring in drawn for edge in of_ring]
            n = len(edges)
            points = np.column_stack(transformer.transform(*np.vstack([begin, end]).T))
            crossing = plane.crossing_edges(points, np.arange(n), np.arange(n, 2 * n))
            tangled = {edges[i] for i in crossing.ravel().tolist()}
            if not tangled:
                break
            changed |= tangled
            for edge in tangled:
                pieces[edge] = 2 * pieces.get(edge, 1)
        else:
            for edge in changed:
                pieces.pop(edge, None)
    if not pieces:
        return None

    def with_points(geometry: Any) -> Any:
        parts = []
        for polygon in shapely.get_parts(geometry):
            exterior, *holes = [cut(shapely.get_coordinates(r))[0] for r in shapely.get_rings(polygon)]
            parts.append(shapely.Polygon(exterior, holes))
        return parts[0] if geometry.geom_type == "Polygon" else shapely.MultiPolygon(parts)

    out = geometries.copy()
    for i, geometry in enumerate(geometries):
        if geometry is None or geometry.geom_type not in ("Polygon", "MultiPolygon") or geometry.is_empty:
            continue
        coordinates = shapely.get_coordinates(geometry).tolist()
        if any((min(a, b), max(a, b)) in pieces for a, b in pairwise(map(tuple, coordinates))):
            out[i] = with_points(geometry)
    return out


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
