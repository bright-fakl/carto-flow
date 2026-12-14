"""
The ``projection=`` argument of the plot functions and animations: which coordinates a result is drawn in.

By default a result is drawn in an equal-area projection, so that the areas on screen are proportional: the one it was
computed in, or Equal Earth for a result computed on the sphere.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .sphere import to_lonlat

__all__ = ["PLANE", "view_crs", "view_frame", "view_geometries"]

#: Marks geometries in the cylindrical plane of the flow cartogram on the sphere.
PLANE = "plane"

_EQUAL_EARTH = 8857
#: Largest step (degrees) of an edge before it is projected.
_STEP = 0.5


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

    With ``densify=False`` no vertices are added and no polygon is split, so that each vertex of the result is one of
    the input, as animations need.
    """
    import geopandas as gpd

    array = np.asarray(geometries, dtype=object)
    if view is None or source is None:
        return array
    if not isinstance(source, str) and _is_plane(source):
        source = PLANE
    if isinstance(source, str):  # PLANE
        if not densify:
            return _plane_vertices(array, view)
        from carto_flow.flow_cartogram.sphere import from_plane

        array, source = np.asarray(from_plane(array), dtype=object), pyproj.CRS.from_epsg(4326)
    series = gpd.GeoSeries(array, crs=source)
    if series.crs == view:
        return array
    if densify and not series.geom_type.isin(["Point", "MultiPoint"]).all():
        # an edge that is straight here is a curve in the view: add vertices before the conversion
        series = _densified(series)
    return np.asarray(series.to_crs(view).values, dtype=object)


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
    from carto_flow.flow_cartogram.sphere import plane_crs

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
    from carto_flow.flow_cartogram.sphere import plane_crs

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
