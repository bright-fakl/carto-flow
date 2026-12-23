"""
The ``projection=`` argument of the plot functions and animations: which coordinates a result is drawn in.

By default a result is drawn in an equal-area projection, so that the areas on screen are proportional: the one it was
computed in, or Equal Earth for a result computed on the sphere.
"""

from __future__ import annotations

import functools
import warnings
from itertools import pairwise
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from shapely.geometry.polygon import orient

from .sphere import _unit_vectors, to_lonlat

__all__ = [
    "PLANE",
    "frame_geometries",
    "horizon",
    "orthographic_center",
    "to_horizon",
    "view_crs",
    "view_frame",
    "view_geometries",
]

#: Marks geometries in the cylindrical plane of the flow cartogram on the sphere.
PLANE = "plane"

_EQUAL_EARTH = 8857
#: Largest step (degrees) of an edge before it is projected.
_STEP = 0.5
#: An azimuthal view turns short steps near the point opposite its center into long ones: within this angle (degrees)
#: of it, edges get vertices at steps of 1/200 of the angle, but not below _FINE_STEP degrees.
_NEAR_ANTIPODE = 40.0
_FINE_STEP = 0.01
#: Distance (degrees) kept from the edge of a map, so that each side of a cut is drawn on its own side.
_OFF_SEAM = 1e-7
#: Grid (degrees) on which the two sides of a cut are joined again.
_JOIN = 1e-6
#: PROJ projections that cut the world along the meridian half a turn from their central one.
_MERIDIAN_EDGE = frozenset({
    "aea", "bonne", "cea", "collg", "eck1", "eck2", "eck3", "eck4", "eck5", "eck6", "eqc", "eqdc", "eqearth",
    "gall", "hammer", "kav7", "lcc", "leac", "merc", "mill", "moll", "natearth", "natearth2", "poly", "robin",
    "sinu", "vandg", "wag1", "wag2", "wag3", "wag4", "wag5", "wag6", "wintri", "aitoff",
})  # fmt: skip


class _AllHidden(ValueError):
    """All shapes of a plot are behind the horizon of its orthographic projection."""


def view_crs(projection: Any, used: Any, input_crs: Any) -> Any:
    """The coordinate system of the axes, or None to draw the coordinates unchanged.

    Parameters
    ----------
    projection : "auto", None or a CRS
        The ``projection`` argument of the plot function. None stands for the coordinate system of the input.
    used : "sphere", CRS or None
        What the result was computed in.
    input_crs : CRS or None
        The coordinate system of the input.
    """
    if projection is None:
        return input_crs
    if isinstance(projection, str) and projection == "auto":
        if isinstance(used, str):  # "sphere"
            return pyproj.CRS.from_epsg(_EQUAL_EARTH)
        return used
    return pyproj.CRS.from_user_input(projection)


def view_geometries(geometries: Any, source: Any, view: Any) -> NDArray:
    """Geometries in the coordinates *source* (a CRS, or :data:`PLANE`), in the coordinates *view*.

    A polygon or line that crosses the left and right edge of a world or conic map in *view* is cut there, and
    becomes a multi-part geometry.

    In an azimuthal *view* (``laea``, ``aeqd``), a polygon that contains the point opposite the center is drawn as the
    part of the disk outside its boundary.

    An orthographic *view* shows one side of the earth. Polygons and lines are cut off at the horizon, and empty when
    wholly behind it (``ValueError`` when all of them are). Points behind it have no finite coordinates.
    """
    import geopandas as gpd

    array = np.asarray(geometries, dtype=object)
    if view is None or source is None:
        return array
    if not isinstance(source, str) and _is_plane(source):
        source = PLANE
    if isinstance(source, str):  # PLANE
        from .plane import from_plane

        array = np.asarray(from_plane(array), dtype=object)
        source = pyproj.CRS.from_epsg(4326)
    series = gpd.GeoSeries(array, crs=source)
    if series.crs == view:
        return array
    if not series.geom_type.isin(["Point", "MultiPoint"]).all():
        # an edge that is straight here is a curve in the view: add vertices before the conversion
        series = _densified(series)
        series = _cut_at_edge(series, view)
        antipode = _antipode(view)
        if antipode is not None:
            return _around_antipode(series, view, antipode)
    center = orthographic_center(view)
    if center is not None:
        series = _on_visible_side(series, center)
    return np.asarray(series.to_crs(view).values, dtype=object)


def frame_geometries(geometries: Any, source: Any, view: Any) -> NDArray:
    """The geometries of one frame of an animation, in the coordinates *view*.

    An animation interpolates in the coordinates *source* of the computation (a CRS, or :data:`PLANE`) and converts
    each frame just before it is drawn, so that shapes are cut as in :func:`view_geometries`. Longitudes in *source*
    may continue past 180. Geometries are unchanged if *source* is a projected system and *view*, and a frame with all
    shapes behind the horizon of an orthographic *view* has empty polygons.

    A frame from the plane of the sphere is drawn vertex by vertex in Equal Earth and in longitude and latitude; only
    the regions that cross longitude 180 are changed.
    """
    array = np.asarray(geometries, dtype=object)
    if view is None or source is None:
        return array
    if not isinstance(source, str) and _is_plane(source):
        source = PLANE
    try:
        if isinstance(source, str):  # PLANE
            return _frame_from_plane(array, view)
        if source.is_geographic:
            array = _into_window(array, 0.0)
        return view_geometries(array, source, view)
    except _AllHidden:
        return np.array([shapely.Polygon()] * len(array), dtype=object)


def _frame_from_plane(array: NDArray, view: Any) -> NDArray:
    """A frame in the plane of the sphere, in the coordinates *view*."""
    from .plane import RADIUS

    meters = float(np.degrees(1.0 / RADIUS))  # degrees of longitude per meter
    straight = view.is_geographic or view.to_epsg() == _EQUAL_EARTH
    central = 0.0 if view.is_geographic else _central_meridian(view)  # None: no edge at a meridian
    # in degrees of longitude along both axes
    degrees = np.asarray(shapely.transform(array, lambda xy: xy * meters), dtype=object)
    window = _into_window(degrees, 0.0 if central is None else central)
    changed = np.array([a is not b for a, b in zip(degrees, window, strict=True)], dtype=bool)
    if not straight:
        edges = _has_edges(window)
        window = window.copy()
        window[edges] = shapely.segmentize(window[edges], _STEP)
        changed |= edges
    array = array.copy()
    array[changed] = shapely.transform(window[changed], lambda xy: xy / meters)
    if central is not None:
        return _plane_vertices(array, view)
    lonlat = pyproj.CRS.from_epsg(4326)
    return view_geometries(_plane_vertices(array, lonlat), lonlat, view)


def _has_edges(array: NDArray) -> NDArray:
    """Which geometries have edges: not missing, and not a polygon collapsed to a point (a region of value zero)."""
    return ~((shapely.area(array) == 0) & (shapely.length(array) == 0)) & ~shapely.is_missing(array)


def _into_window(array: NDArray, central: float) -> NDArray:
    """Geometries with longitude as x, cut and moved to within half a turn of *central*.

    Geometries already there are returned as they are.
    """
    west, _, east, _ = shapely.bounds(array).T
    outside = np.flatnonzero((west < central - 180.0 - _OFF_SEAM) | (east > central + 180.0 + _OFF_SEAM))
    if not len(outside):
        return array
    out = array.copy()
    edge = central + 180.0
    for i in outside:
        first = edge + 360.0 * np.ceil((west[i] + _OFF_SEAM - edge) / 360.0)
        meridians = np.arange(first, east[i] - _OFF_SEAM, 360.0)
        geometry = array[i]
        dimension = shapely.get_dimensions(geometry)
        if len(meridians) and dimension > 0:
            if dimension == 2 and not geometry.is_valid:  # clipping a polygon that crosses itself adds area
                valid = shapely.get_parts(shapely.get_parts(shapely.make_valid(geometry)))
                geometry = shapely.multipolygons(valid[shapely.get_dimensions(valid) == 2])
            geometry = _split_at_meridians(geometry, meridians)
        parts = shapely.get_parts(shapely.get_parts(geometry))
        moved = []
        for part in parts:
            left, _, right, _ = part.bounds
            turns = np.round(((left + right) / 2.0 - central) / 360.0)
            moved.append(shapely.transform(part, lambda xy, t=turns: xy - [360.0 * t, 0.0]) if turns else part)
        if len(moved) == 1:
            out[i] = moved[0]
        elif moved:
            many = shapely.multipolygons if dimension == 2 else shapely.multilinestrings
            out[i] = many(moved)
    return out


def _antipode(view: Any) -> tuple[float, float] | None:
    """Longitude and latitude of the point opposite the center of *view* if it is ``laea`` or ``aeqd``, else None."""
    with warnings.catch_warnings():  # the PROJ form of a CRS does not hold all of it
        warnings.simplefilter("ignore", UserWarning)
        parameters = view.to_dict()
    if parameters.get("proj") not in ("laea", "aeqd"):
        return None
    return float(parameters.get("lon_0", 0.0)) % 360.0 - 180.0, -float(parameters.get("lat_0", 0.0))


def _disk_edge(project: Any, view: Any, antipode: tuple[float, float]) -> Any:
    """The ring around the disk of an azimuthal view: the image of the point opposite its center."""
    lon, lat = antipode
    angle = np.linspace(0.0, 2.0 * np.pi, 1441)[:-1]
    around = np.column_stack([lon + 0.001 * np.cos(angle) / np.cos(np.radians(lat)), lat + 0.001 * np.sin(angle)])
    edge = project(shapely.linearrings(around))
    with warnings.catch_warnings():  # the PROJ form of a CRS does not hold all of it
        warnings.simplefilter("ignore", UserWarning)
        parameters = view.to_dict()
    if parameters.get("proj") != "aeqd":
        return edge
    # on an ellipsoid the shortest paths to points near the antipode do not go around evenly; the edge is a circle
    center = np.array([float(parameters.get("x_0", 0.0)), float(parameters.get("y_0", 0.0))])
    radius = np.hypot(*(shapely.get_coordinates(edge) - center).T).max()
    return shapely.linearrings(center + radius * np.column_stack([np.cos(angle), np.sin(angle)]))


def _around_antipode(series: Any, view: Any, antipode: tuple[float, float]) -> NDArray:
    """Geometries in longitude and latitude in the azimuthal *view*.

    The point opposite the center is the whole edge of the disk. A polygon around it lies outside the image of its
    boundary, not inside: it is the disk, or the hole around that point, with the other rings as holes.
    """
    array = np.asarray(series.values, dtype=object).copy()
    to_view = pyproj.Transformer.from_crs(series.crs, view, always_xy=True)

    def project(geometry: Any) -> Any:
        return shapely.transform(geometry, lambda xy: np.column_stack(to_view.transform(xy[:, 0], xy[:, 1])))

    lon, lat = antipode
    opposite = _unit_vectors(np.array([lon]), np.array([lat]))[0]
    areas = (shapely.get_dimensions(array) == 2) & _has_edges(array)
    around: dict[int, list] = {}
    for i in np.flatnonzero(areas):
        xy = shapely.get_coordinates(array[i])
        nearest = np.degrees(np.arccos(np.clip(_unit_vectors(xy[:, 0], xy[:, 1]) @ opposite, -1, 1).max()))
        if nearest < _NEAR_ANTIPODE:
            array[i] = shapely.segmentize(array[i], min(max(nearest / 200.0, _FINE_STEP), _STEP))
        _, south, _, north = array[i].bounds
        if not south < lat < north:
            continue
        # longitudes within half a turn of the point, joined again where the input is split at longitude 180 or the
        # cut was made: an edge there would run through the point
        parts = shapely.get_parts(_into_window(array[i : i + 1], lon)[0])
        if len(parts) > 1:
            parts = shapely.get_parts(shapely.union_all(shapely.make_valid(parts), grid_size=_JOIN))
        shells = [shapely.Polygon(part.exterior) for part in parts]
        inside = [any(shapely.contains_xy(shell, lon + turn, lat) for turn in (-360, 0, 360)) for shell in shells]
        if any(inside):
            around[i] = list(zip(parts, inside, strict=True))
    out = np.asarray(project(array), dtype=object)
    if not around:
        return out
    disk = _disk_edge(project, view, antipode)
    for i, parts in around.items():
        polygons: list = []
        for part, inside in parts:
            if not inside:
                polygons.append(project(part))
                continue
            outer, inner = disk, [project(part.exterior)]
            for ring in part.interiors:
                hole = shapely.Polygon(ring)
                if any(shapely.contains_xy(hole, lon + turn, lat) for turn in (-360, 0, 360)):
                    outer = project(ring)
                else:
                    inner.append(project(ring))
            polygons.append(shapely.Polygon(outer, inner))
        pieces = shapely.get_parts(shapely.get_parts(shapely.make_valid(np.array(polygons, dtype=object))))
        pieces = [orient(p) for p in pieces[(shapely.get_dimensions(pieces) == 2) & ~shapely.is_empty(pieces)]]
        out[i] = pieces[0] if len(pieces) == 1 else shapely.multipolygons(pieces)
    return out


def orthographic_center(view: Any) -> tuple[float, float] | None:
    """Longitude and latitude at the center of *view* if it is an orthographic projection, else None."""
    if view is None:
        return None
    with warnings.catch_warnings():  # the PROJ form of a CRS does not hold all of it
        warnings.simplefilter("ignore", UserWarning)
        parameters = view.to_dict()
    if parameters.get("proj") != "ortho":
        return None
    return float(parameters.get("lon_0", 0.0)), float(parameters.get("lat_0", 0.0))


def _on_visible_side(series: Any, center: tuple[float, float]) -> Any:
    """Polygons and lines, without the part behind the horizon seen from above *center*; points are unchanged."""
    import geopandas as gpd

    from ..globe import _visible_side

    dimensions = shapely.get_dimensions(np.asarray(series.values, dtype=object))
    shapes = np.flatnonzero((dimensions > 0) & ~shapely.is_empty(np.asarray(series.values, dtype=object)))
    if not len(shapes):
        return series
    if not series.crs.is_geographic:
        series = series.to_crs(series.crs.geodetic_crs)
    out = np.asarray(series.values, dtype=object).copy()
    visible = _visible_side(center)
    # a polygon collapsed to a point (a region of value zero) has no part to cut off
    collapsed = (shapely.area(out[shapes]) == 0) & (shapely.length(out[shapes]) == 0)
    for i in shapes[collapsed]:
        if not shapely.intersects(out[i], visible):
            out[i] = shapely.Polygon()
    shapes = shapes[~collapsed]
    clipped = shapely.intersection(shapely.make_valid(out[shapes]), visible)
    for i, geometry in zip(shapes, clipped, strict=True):
        # without the points and lines left where a shape only touches the horizon
        parts = shapely.get_parts(shapely.get_parts(geometry))
        parts = parts[(shapely.get_dimensions(parts) == dimensions[i]) & ~shapely.is_empty(parts)]
        many = shapely.multipolygons if dimensions[i] == 2 else shapely.multilinestrings
        if len(parts) == 1:
            out[i] = parts[0]
        elif len(parts):
            out[i] = many(parts)
        else:
            out[i] = shapely.Polygon() if dimensions[i] == 2 else shapely.LineString()
    if all(geometry is None or geometry.is_empty for geometry in out):
        raise _AllHidden("Nothing to draw: all shapes are behind the horizon of the orthographic projection.")
    return gpd.GeoSeries(out, index=series.index, crs=series.crs)


#: Angle from the center of an orthographic view to the horizon drawn, just inside the true one.
_HORIZON = 0.999 * np.pi / 2


def horizon(center: tuple[float, float], angle: NDArray) -> NDArray:
    """Longitude and latitude of the points of the horizon seen from above *center*, at the azimuths *angle*."""
    c = _unit_vectors(np.array([center[0]]), np.array([center[1]]))[0]
    lon = np.radians(center[0])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.cross(c, east)
    toward = np.cos(angle)[:, None] * east + np.sin(angle)[:, None] * north
    x, y, z = (np.cos(_HORIZON) * c + np.sin(_HORIZON) * toward).T
    return np.column_stack([np.degrees(np.arctan2(y, x)), np.degrees(np.arctan2(z, np.hypot(x, y)))])


def to_horizon(geometry: Any, center: tuple[float, float]) -> Any:
    """*geometry* in longitude and latitude with the vertices behind the horizon moved onto it.

    The number and order of the vertices are kept. A geometry wholly behind the horizon has all of them in one point.
    """
    c = _unit_vectors(np.array([center[0]]), np.array([center[1]]))[0]
    lon = np.radians(center[0])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.cross(c, east)

    def convert(xy: NDArray) -> NDArray:
        vectors = _unit_vectors(xy[:, 0], xy[:, 1])
        hidden = vectors @ c < np.cos(_HORIZON)
        # the same places: PROJ rejects longitudes more than about 570 degrees from 0
        xy = np.where(np.abs(xy[:, :1]) > 180.0, np.column_stack([(xy[:, 0] + 180.0) % 360.0 - 180.0, xy[:, 1]]), xy)
        if not hidden.any():
            return xy
        moved = horizon(center, np.arctan2(vectors @ north, vectors @ east))
        if hidden.all():
            moved = np.tile(moved[0], (len(xy), 1))
        return np.where(hidden[:, None], moved, xy)

    return shapely.transform(geometry, convert)


def _densified(series: Any) -> Any:
    """Polygons with vertices added along their edges; projected ones are returned in longitude and latitude."""
    import geopandas as gpd

    array = np.asarray(series.values, dtype=object)
    # a polygon collapsed to a point (a region of value zero) has no edges
    edges = ~((shapely.area(array) == 0) & (shapely.length(array) == 0)) & ~shapely.is_missing(array)
    if series.crs.is_geographic:
        dense = array.copy()
        dense[edges] = shapely.segmentize(array[edges], _STEP)
        return gpd.GeoSeries(dense, crs=series.crs)
    geographic = series.crs.geodetic_crs
    dense = np.asarray(series.to_crs(geographic).values, dtype=object).copy()
    dense[edges] = np.asarray(to_lonlat(series[edges]).values, dtype=object)
    return gpd.GeoSeries(dense, crs=geographic)


def _central_meridian(view: Any) -> float | None:
    """The central meridian of a world or conic map, whose edge is half a turn from it; None for other views."""
    with warnings.catch_warnings():  # the PROJ form of a CRS does not hold all of it
        warnings.simplefilter("ignore", UserWarning)
        parameters = view.to_dict()
    if parameters.get("proj") not in _MERIDIAN_EDGE:
        return None
    return float(parameters.get("lon_0", 0.0))


def _cut_at_edge(series: Any, view: Any) -> Any:
    """Polygons and lines split where they cross the edge of the map; else they are drawn across all of it."""
    import geopandas as gpd

    central = _central_meridian(view)
    if central is None or central % 360.0 == 0.0:
        return series  # geometries in longitude and latitude are already split at 180
    edge = (central + 360.0) % 360.0 - 180.0
    geographic = view.geodetic_crs
    if series.crs != geographic:
        series = series.to_crs(geographic)
    array = np.asarray(series.values, dtype=object)
    west, _, east, _ = shapely.bounds(array).T
    # the first meridian of the edge, turn by turn, that is not west of the geometry
    first = edge + 360.0 * np.ceil((west - _OFF_SEAM - edge) / 360.0)
    # a polygon collapsed to a point (a region of value zero) has nothing to cut
    crossing = (first <= east + _OFF_SEAM) & ~((shapely.area(array) == 0) & (shapely.length(array) == 0))
    if not crossing.any():
        return series
    out = array.copy()
    for i in np.flatnonzero(crossing):
        out[i] = _split_at_meridians(array[i], np.arange(first[i], east[i] + _OFF_SEAM, 360.0))
    return gpd.GeoSeries(out, index=series.index, crs=geographic)


def _split_at_meridians(geometry: Any, meridians: NDArray) -> Any:
    """A polygon or line in longitude and latitude, split at *meridians*."""
    west, south, east, north = geometry.bounds
    limits = [west - 1.0, *meridians, east + 1.0]
    dimension = shapely.get_dimensions(geometry)
    parts: list = []
    for left, right in pairwise(limits):
        left, right = left + _OFF_SEAM, right - _OFF_SEAM
        piece = shapely.clip_by_rect(geometry, left, south - 1.0, right, north + 1.0)
        # clipping leaves points and lines where a polygon only touches the edge
        pieces = shapely.get_parts(shapely.get_parts(piece))
        parts += list(pieces[(shapely.get_dimensions(pieces) == dimension) & ~shapely.is_empty(pieces)])
    if not parts:  # narrower than the distance kept from the edge
        return geometry
    split = shapely.multipolygons(parts) if dimension == 2 else shapely.multilinestrings(parts)
    # the edge of the map is a curve in the view
    return shapely.segmentize(split, _STEP)


def view_frame(frame: Any, view: Any, columns: tuple[str, ...] | None = None) -> Any:
    """A copy of a GeoDataFrame or GeoSeries in the coordinates *view*; unchanged if either has none."""
    import geopandas as gpd

    if frame is None or view is None or frame.crs is None or frame.crs == view:
        return frame
    if isinstance(frame, gpd.GeoSeries):
        return gpd.GeoSeries(view_geometries(frame.values, frame.crs, view), index=frame.index, crs=view)
    name = frame.geometry.name
    out = frame.copy()
    for column in columns or (name,):
        out[column] = gpd.GeoSeries(view_geometries(frame[column].values, frame.crs, view), index=frame.index, crs=view)
    return out.set_geometry(name).set_crs(view, allow_override=True)


def _is_plane(crs: Any) -> bool:
    from .plane import plane_crs

    return bool(crs == plane_crs())


def keyframe_frames(sources: Any, frames: list, projection: Any) -> tuple[list, Any, Any]:
    """The keyframes of an animation in the coordinates it interpolates in, those coordinates, and those of its axes.

    The coordinates are those of the first cartogram among *sources*; a plain GeoDataFrame in another system is
    converted to them, vertex by vertex. Without a cartogram they are those of the first frame that has a system. The
    system of the axes is None if the keyframes are drawn as they are. :func:`frame_geometries` converts a frame.
    """
    cartogram = next((source for source in sources if hasattr(source, "_view_coordinates")), None)
    if cartogram is not None:
        source, view = cartogram._view_coordinates(projection)
    else:
        source = next((f.crs for f in frames if getattr(f, "crs", None) is not None), None)
        if source is not None and _is_plane(source):
            source = PLANE
        if isinstance(projection, str) and projection == "auto":
            view = view_crs("auto", "sphere", None) if isinstance(source, str) else None
        else:
            view = None if projection is None else pyproj.CRS.from_user_input(projection)
    if view is None or source is None:
        return frames, None, None
    out = []
    for item, frame in zip(sources, frames, strict=True):
        if hasattr(item, "_view_coordinates"):
            crs = item._view_coordinates(projection)[0]
        else:
            crs = getattr(frame, "crs", None)
        out.append(_in_coordinates(frame, crs, source))
    if isinstance(source, str) or source.is_geographic:
        out = _same_turn(out, _turn(source))
    return out, source, view


def _turn(source: Any) -> float:
    """One turn around the earth, in units of x of the coordinates *source*."""
    if isinstance(source, str):  # PLANE
        from .plane import RADIUS

        return 2.0 * np.pi * RADIUS
    return 360.0


def _in_coordinates(frame: Any, crs: Any, target: Any) -> Any:
    """A keyframe in the coordinates *crs*, in the coordinates *target*, vertex by vertex."""
    import geopandas as gpd

    if crs is None:
        return frame
    if not isinstance(crs, str) and _is_plane(crs):
        crs = PLANE
    if isinstance(crs, str) and isinstance(target, str):
        return frame
    if not isinstance(crs, str) and not isinstance(target, str) and crs == target:
        return frame
    array = np.asarray(frame.geometry.values, dtype=object)
    lonlat = pyproj.CRS.from_epsg(4326)
    if isinstance(crs, str):  # PLANE
        array, crs = _plane_vertices(array, lonlat), lonlat
    goal = lonlat if isinstance(target, str) else target
    if crs != goal:
        array = np.asarray(gpd.GeoSeries(array, crs=crs).to_crs(goal).values, dtype=object)
    if isinstance(target, str):
        from .plane import lonlat_to_plane

        array = np.asarray(shapely.transform(array, lonlat_to_plane), dtype=object)
    # no coordinate system: the frame has that of the computation, which may be the plane of the sphere
    attributes = frame.drop(columns=frame.geometry.name)
    return gpd.GeoDataFrame(attributes, geometry=gpd.GeoSeries(array, index=frame.index))


def _ring_sizes(geometry: Any) -> list[int]:
    """The number of vertices of each ring or line of a geometry."""
    parts = shapely.get_parts(geometry)
    if shapely.get_dimensions(geometry) == 2:
        parts = shapely.get_rings(parts)
    return [int(n) for n in shapely.get_num_coordinates(parts)]


def _same_turn(frames: list, turn: float) -> list:
    """Keyframes with each vertex less than half a turn from the vertex of the keyframe before.

    A vertex interpolated between longitudes 179 and -179 then crosses longitude 180, not the whole map. Geometries
    with different numbers of vertices are left as they are.
    """
    import geopandas as gpd

    out = [frames[0]]
    for frame in frames[1:]:
        before = np.asarray(out[-1].geometry.values, dtype=object)
        array = np.asarray(frame.geometry.values, dtype=object).copy()
        changed = False
        for i, (a, b) in enumerate(zip(before, array, strict=False)):
            if a is None or b is None or _ring_sizes(a) != _ring_sizes(b):
                continue
            start, end = shapely.get_coordinates(a), shapely.get_coordinates(b)
            turns = np.round((end[:, 0] - start[:, 0]) / turn)
            if turns.any():
                end[:, 0] -= turn * turns
                array[i] = shapely.set_coordinates(np.array([b], dtype=object), end)[0]
                changed = True
        if changed:
            frame = frame.copy()
            frame[frame.geometry.name] = gpd.GeoSeries(array, index=frame.index, crs=frame.crs)
        out.append(frame)
    return out


@functools.lru_cache(maxsize=8)
def _from_plane_to(view: Any) -> tuple[Any, Any]:
    """Transformers from the plane to longitude and latitude, and from there to *view*; made once per view."""
    from .plane import plane_crs

    return (
        pyproj.Transformer.from_crs(plane_crs(), 4326, always_xy=True),
        pyproj.Transformer.from_crs(4326, view, always_xy=True),
    )


def _plane_vertices(geometries: NDArray, view: Any) -> NDArray:
    """The plane of the sphere in the coordinates *view*, vertex by vertex. The structure of the geometries is kept."""
    to_geographic, project = _from_plane_to(view)
    meters_per_degree = to_geographic.transform(1.0, 0.0)[0]  # degrees of longitude per meter of the plane
    equal_earth = view.to_epsg() == _EQUAL_EARTH

    def convert(xy: NDArray) -> NDArray:
        longitude = xy[:, 0] * meters_per_degree
        latitude = np.asarray(to_geographic.transform(np.zeros(len(xy)), xy[:, 1])[1])
        # just inside the poles: a pole that is opposite the center of an azimuthal view has no finite position
        latitude = np.clip(latitude, -90.0 + 1e-7, 90.0 - 1e-7)
        if equal_earth:  # x is proportional to the longitude along a parallel
            per_degree, y = project.transform(np.ones(len(xy)), latitude)
            return np.column_stack([longitude * per_degree, y])
        if view.is_geographic:
            return np.column_stack([longitude, latitude])
        # the same place on the earth; PROJ rejects longitudes more than about 570 degrees from 0
        return np.column_stack(project.transform((longitude + 180.0) % 360.0 - 180.0, latitude))

    return np.asarray(shapely.transform(geometries, convert), dtype=object)
