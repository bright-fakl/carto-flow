"""
One local equal-area projection per region.

For cartograms that work on each region alone. Each region is projected to a Lambert azimuthal equal-area projection
centered on the region, the planar method runs on the projected regions, and each result is converted back with the
projection of its region. Areas are those on the ellipsoid, and a region split at the antimeridian is one piece in its
projection.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from shapely.geometry.base import BaseGeometry

from .sphere import DEFAULT_DENSIFY, _check_hemisphere, _convert, ellipsoid_parameters, to_lonlat

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = ["LocalProjections"]

# Grid (meters) on which the two sides of a region split at the antimeridian are joined.
_SEAM_GRID = 1.0


class LocalProjections:
    """The regions of a GeoDataFrame, each in its own equal-area projection.

    Parameters
    ----------
    gdf : GeoDataFrame
        Polygons in longitude and latitude, with edges taken as geodesics, or in a projected coordinate system.

    Attributes
    ----------
    source : GeoDataFrame
        The input in longitude and latitude.
    frame : GeoDataFrame
        A copy of the input with each geometry in meters in the projection of its region, without a coordinate system.
    """

    source: gpd.GeoDataFrame
    frame: gpd.GeoDataFrame

    def __init__(self, gdf: gpd.GeoDataFrame) -> None:
        crs = getattr(gdf, "crs", None)
        if crs is None:
            raise ValueError("projection='sphere' needs input with a coordinate system")
        self.source = to_lonlat(gdf) if crs.is_projected else gdf
        self._crs = self.source.crs
        _check_hemisphere(self.source)
        self._shape = ellipsoid_parameters(self._crs)

        self._projections: list[pyproj.Proj | None] = []
        local = []
        for geometry in self.source.geometry.values:
            if geometry is None or geometry.is_empty:
                self._projections.append(None)
                local.append(geometry)
                continue
            projection, projected = local_projection(geometry, self._shape)
            self._projections.append(projection)
            local.append(projected)
        frame = self.source.copy()
        name = self.source.geometry.name
        frame[name] = type(self.source.geometry)(local, index=self.source.index, crs=self._crs)
        self.frame = frame.set_crs(None, allow_override=True)

    def to_region(self, position: int, geometry: BaseGeometry) -> BaseGeometry:
        """*geometry*, in longitude and latitude, in the projection of the region at *position*."""
        projection = self._projections[position]
        return geometry if projection is None else _forward(geometry, projection)

    def from_region(self, position: int, geometry: Any) -> Any:
        """*geometry* from the projection of the region at *position* to longitude and latitude, split at 180."""
        projection = self._projections[position]
        if projection is None or geometry is None or geometry.is_empty:
            return geometry
        if geometry.area > 0 or geometry.length > 0:
            geometry = shapely.segmentize(geometry, DEFAULT_DENSIFY)
        return _convert(geometry, _inverse(projection), split=True)

    def restore_points(self, points: Any, positions: NDArray) -> NDArray:
        """Longitude and latitude of points; *positions* is the region of each point."""
        xy = shapely.get_coordinates(np.asarray(points, dtype=object))
        lonlat = np.empty_like(xy)
        for position in np.unique(positions):
            rows = np.flatnonzero(positions == position)
            lonlat[rows] = _inverse(self._projections[position])(xy[rows])
        return shapely.points(lonlat)

    def restore(self, geometries: Any) -> gpd.GeoSeries:
        """Convert projected geometries back to longitude and latitude.

        Parameters
        ----------
        geometries : sequence of geometries
            One geometry per region, in the order of the input, each in the projection of its region.

        Returns
        -------
        GeoSeries
            Split at the antimeridian, with the index of the input.
        """
        import geopandas as gpd

        out = [
            self.from_region(position, geometry)
            for position, geometry in zip(range(len(self.source)), geometries, strict=True)
        ]
        return gpd.GeoSeries(out, index=self.source.index, crs=self._crs)


def local_projection(geometry: BaseGeometry, ellipsoid: str) -> tuple[pyproj.Proj, BaseGeometry]:
    """An equal-area projection centered on *geometry*, in longitude and latitude, and *geometry* in it.

    *ellipsoid* are the PROJ parameters of the ellipsoid (:func:`.sphere.ellipsoid_parameters`).
    """

    def laea(lon: float, lat: float) -> pyproj.Proj:
        return pyproj.Proj(f"+proj=laea +lon_0={lon!r} +lat_0={lat!r} {ellipsoid}")

    # First center: the mean direction of the boundary vertices; then the centroid of the projected region, so
    # that the density of the vertices does not matter.
    lon, lat = np.radians(shapely.get_coordinates(geometry)).T
    mean = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]).mean(axis=1)
    center = (
        float(np.degrees(np.arctan2(mean[1], mean[0]))),
        float(np.degrees(np.arctan2(mean[2], np.hypot(mean[0], mean[1])))),
    )
    projection = laea(*center)
    projected = _forward(geometry, projection)
    if projected.area > 0:
        centroid = projected.centroid
        lon_c, lat_c = projection(centroid.x, centroid.y, inverse=True)
        projection = laea(float(lon_c), float(lat_c))
        projected = _forward(geometry, projection)
    return projection, projected


def _inverse(projection: pyproj.Proj) -> Callable[[NDArray], NDArray]:
    def inverse(xy: NDArray) -> NDArray:
        # pyproj treats arrays of one element as scalars, with a deprecation warning
        x, y = (np.repeat(xy, 2, axis=0) if len(xy) == 1 else xy).T
        return np.column_stack(projection(x, y, inverse=True))[: len(xy)]

    return inverse


def _forward(geometry: BaseGeometry, projection: pyproj.Proj) -> BaseGeometry:
    """*geometry* in the local projection, joined where it is split at the antimeridian."""
    projected = shapely.transform(geometry, lambda c: np.column_stack(projection(c[:, 0], c[:, 1])))
    if projected.area == 0:
        return projected
    west, _, east, _ = geometry.bounds
    if west > -180.0 + 1e-6 or east < 180.0 - 1e-6:
        return projected
    polygons = shapely.get_parts(shapely.make_valid(projected))
    polygons = shapely.set_precision(polygons[shapely.area(polygons) > 0], _SEAM_GRID)
    return shapely.union_all(polygons)
