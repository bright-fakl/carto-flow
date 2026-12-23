"""
The ``projection=`` argument of the plot functions and animations: which coordinates a result is drawn in.

By default a result is drawn in an equal-area projection, so that the areas on screen are proportional: the one it was
computed in, or Equal Earth for a result computed on the sphere.
"""

from __future__ import annotations

import warnings
from itertools import pairwise
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .sphere import _unit_vectors, to_lonlat

__all__ = [
    "PLANE",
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
#: Distance (degrees) kept from the edge of a map, so that each side of a cut is drawn on its own side.
_OFF_SEAM = 1e-7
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


def view_geometries(geometries: Any, source: Any, view: Any, densify: bool = True) -> NDArray:
    """Geometries in the coordinates *source* (a CRS, or :data:`PLANE`), in the coordinates *view*.

    A polygon or line that crosses the left and right edge of a world or conic map in *view* is cut there, and
    becomes a multi-part geometry.

    With ``densify=False`` no vertices are added and no polygon is split, so that each vertex of the result is one of
    the input, as animations need.

    An orthographic *view* shows one side of the earth. Polygons and lines are cut off at the horizon, and empty when
    wholly behind it (``ValueError`` when all of them are); with ``densify=False`` the vertices behind it are moved
    onto it instead, and a geometry wholly behind it has all its vertices in one point. Points behind it have no finite
    coordinates.
    """
    import geopandas as gpd

    array = np.asarray(geometries, dtype=object)
    if view is None or source is None:
        return array
    if not isinstance(source, str) and _is_plane(source):
        source = PLANE
    if isinstance(source, str):  # PLANE
        if not densify and orthographic_center(view) is None:
            return _plane_vertices(array, view)
        if not densify:  # vertex by vertex to longitude and latitude, which the horizon is applied to below
            array = _plane_vertices(array, pyproj.CRS.from_epsg(4326))
        else:
            from .plane import from_plane

            array = np.asarray(from_plane(array), dtype=object)
        source = pyproj.CRS.from_epsg(4326)
    series = gpd.GeoSeries(array, crs=source)
    if series.crs == view:
        return array
    if densify and not series.geom_type.isin(["Point", "MultiPoint"]).all():
        # an edge that is straight here is a curve in the view: add vertices before the conversion
        series = _densified(series)
        series = _cut_at_edge(series, view)
    center = orthographic_center(view)
    if center is not None:
        series = _on_visible_side(series, center, densify)
    return np.asarray(series.to_crs(view).values, dtype=object)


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


def _on_visible_side(series: Any, center: tuple[float, float], densify: bool) -> Any:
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
    if not densify:
        for i in shapes:
            out[i] = to_horizon(out[i], center)
    else:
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


def _edge_meridian(view: Any) -> float | None:
    """The longitude of the left and right edge of a map in *view*, if it is not 180."""
    with warnings.catch_warnings():  # the PROJ form of a CRS does not hold all of it
        warnings.simplefilter("ignore", UserWarning)
        parameters = view.to_dict()
    central = float(parameters.get("lon_0", 0.0))
    if parameters.get("proj") not in _MERIDIAN_EDGE or central % 360.0 == 0.0:
        return None  # geometries in longitude and latitude are already split at 180
    return (central + 360.0) % 360.0 - 180.0


def _cut_at_edge(series: Any, view: Any) -> Any:
    """Polygons and lines split where they cross the edge of the map; else they are drawn across all of it."""
    import geopandas as gpd

    edge = _edge_meridian(view)
    if edge is None:
        return series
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


def keyframe_frames(sources: Any, frames: list, projection: Any) -> list:
    """The keyframes of an animation in the coordinates of its axes, without added vertices.

    The coordinates are those of the first cartogram among *sources*; a plain GeoDataFrame in another system is
    converted to them.
    """
    import geopandas as gpd

    cartogram = next((source for source in sources if hasattr(source, "_view")), None)
    if cartogram is not None:
        view = cartogram._view(projection)
    elif isinstance(projection, str) and projection == "auto":
        crs = getattr(frames[0], "crs", None)
        view = view_crs("auto", "sphere", None) if crs is not None and _is_plane(crs) else None
    else:
        view = None if projection is None else pyproj.CRS.from_user_input(projection)
    if view is None:
        return frames
    out = []
    for source, frame in zip(sources, frames, strict=True):
        if hasattr(source, "_view"):
            geometries = source._view_geometries(frame.geometry.values, projection, keep_vertices=True)
        elif frame.crs is not None and frame.crs != view:
            geometries = view_geometries(frame.geometry.values, frame.crs, view, densify=False)
        else:
            out.append(frame)
            continue
        converted = frame.copy()
        converted[frame.geometry.name] = gpd.GeoSeries(geometries, index=frame.index, crs=view)
        out.append(converted.set_crs(view, allow_override=True))
    return out


def _plane_vertices(geometries: NDArray, view: Any) -> NDArray:
    """The plane of the sphere in the coordinates *view*, vertex by vertex.

    The structure of the geometries is kept. In Equal Earth, a vertex that has moved past longitude 180 stays next to
    its neighbors, outside the outline of the map.
    """
    from .plane import plane_crs

    to_geographic = pyproj.Transformer.from_crs(plane_crs(), 4326, always_xy=True)
    project = pyproj.Transformer.from_crs(4326, view, always_xy=True)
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
