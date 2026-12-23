"""The cylindrical equal-area plane of the sphere that has the area of the earth.

``x = R * longitude`` and ``y = R * sin(authalic latitude)``: a rectangle of width ``2 pi R`` and height ``2 R`` whose
areas are the areas on the earth. A region around a pole is closed along the pole line.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .densify import segmentize_exact_array
from .sphere import DEFAULT_DENSIFY, _convert, to_lonlat

if TYPE_CHECKING:
    import geopandas as gpd

__all__ = ["RADIUS", "from_plane", "lonlat_to_plane", "plane_crs", "plane_to_lonlat", "to_plane"]

_WGS84 = pyproj.CRS.from_epsg(4326)
_GEOD = pyproj.Geod(ellps="WGS84")
_A, _E2 = _GEOD.a, _GEOD.es


def _authalic_radius() -> float:
    e = np.sqrt(_E2)
    q_pole = 1.0 + (1.0 - _E2) / (2.0 * e) * np.log((1.0 + e) / (1.0 - e))
    return float(_A * np.sqrt(q_pole / 2.0))


#: Radius of the sphere with the area of the WGS 84 ellipsoid, in meters.
RADIUS = _authalic_radius()


def plane_crs() -> pyproj.CRS:
    """The coordinate system of the plane: cylindrical equal-area with the proportions of the authalic sphere."""
    # PROJ's cea on the ellipsoid has x = a k0 * longitude; k0 = R / a is set through the latitude of true scale.
    k2 = (RADIUS / _A) ** 2
    standard = float(np.degrees(np.arcsin(np.sqrt((1.0 - k2) / (1.0 - k2 * _E2)))))
    return pyproj.CRS.from_proj4(f"+proj=cea +lat_ts={standard!r} +lon_0=0 +ellps=WGS84 +units=m +no_defs")


def to_plane(gdf: gpd.GeoDataFrame, option: str = "projection='sphere'") -> gpd.GeoDataFrame:
    """The regions in the plane of the sphere domain.

    Longitudes are not wrapped: a polygon whose longitudes continue beyond ±180 stays in one piece. Projected input is
    converted to longitude and latitude first. Repeated points and runs along a pole line or back and forth along the
    antimeridian are removed, and a ring around a pole is closed along it from its vertex nearest to the pole, as the
    morph does. *option* is how the error messages name the request.
    """
    from ..flow_cartogram.sphere_rings import SphereRings

    if gdf.crs is None:
        raise ValueError(f"{option} needs input with a coordinate system")
    lonlat = to_lonlat(gdf) if gdf.crs.is_projected else gdf.to_crs(_WGS84)
    geometries = np.asarray(lonlat.geometry.values, dtype=object)
    _check_rings(geometries, gdf.index, option)

    crs = plane_crs()
    plane = np.array(
        [g if g is None or g.is_empty else shapely.transform(g, lonlat_to_plane) for g in geometries], dtype=object
    )
    # a region collapsed to a point has no rings to clean and stays as it is; a stand-in keeps the row numbers
    collapsed = shapely.area(plane) == 0
    collapsed &= ~shapely.is_empty(plane)
    cleaned = np.array(
        SphereRings(np.where(collapsed, shapely.box(0.0, 0.0, 1e5, 1e5), plane)).geometries(), dtype=object
    )
    out = lonlat.copy()
    name = lonlat.geometry.name
    out[name] = type(lonlat.geometry)(np.where(collapsed, plane, cleaned), index=lonlat.index, crs=lonlat.crs)
    return out.set_crs(crs, allow_override=True)


@functools.lru_cache(maxsize=1)
def _forward() -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(_WGS84, plane_crs(), always_xy=True)


def lonlat_to_plane(coordinates: NDArray) -> NDArray:
    """Plane coordinates of longitudes and latitudes in degrees (columns), longitudes not wrapped."""
    lat = np.resize(coordinates[:, 1], max(len(coordinates), 2))  # pyproj converts a single point through a scalar
    _, y = _forward().transform(np.zeros(len(lat)), lat)
    y = y[: len(coordinates)]
    return np.column_stack([RADIUS * np.radians(coordinates[:, 0]), np.clip(y, -RADIUS, RADIUS)])


@functools.lru_cache(maxsize=1)
def _inverse() -> pyproj.Transformer:
    return pyproj.Transformer.from_crs(plane_crs(), _WGS84, always_xy=True)


def plane_to_lonlat(coordinates: NDArray) -> NDArray:
    """Longitudes and latitudes in degrees (columns) of plane coordinates, longitudes not wrapped."""
    y = np.resize(np.clip(coordinates[:, 1], -RADIUS, RADIUS), max(len(coordinates), 2))
    _, lat = _inverse().transform(np.zeros(len(y)), y)
    lat = lat[: len(coordinates)]
    return np.column_stack([np.degrees(coordinates[:, 0] / RADIUS), lat])


def _check_rings(geometries: NDArray, index: Any, option: str) -> None:
    """Reject rings with an edge that jumps across the antimeridian, which would cross the whole map instead."""
    rings, region = shapely.get_rings(geometries, return_index=True)
    coordinates, ring = shapely.get_coordinates(rings, return_index=True)
    jump = (ring[1:] == ring[:-1]) & (np.abs(np.diff(coordinates[:, 0])) > 180.0)
    # an edge along a pole is a single point on the earth
    jump &= ~((np.abs(coordinates[1:, 1]) > 90.0 - 1e-9) & (np.abs(coordinates[:-1, 1]) > 90.0 - 1e-9))
    if jump.any():
        rows = index[np.unique(region[ring[:-1][jump]])].tolist()
        raise ValueError(
            f"{option}: rows {rows[:10]!r} have edges that span more than 180 degrees of longitude. Split "
            "polygons at longitude 180, and close a polygon around a pole along the antimeridian and the pole."
        )


def from_plane(geometries: Any) -> NDArray[np.object_]:
    """Longitude and latitude of geometries in the plane, split at the antimeridian."""
    out = np.empty(len(geometries), dtype=object)
    for i, geometry in enumerate(geometries):
        if geometry is None or geometry.is_empty:
            out[i] = geometry
            continue
        if geometry.area > 0 or geometry.length > 0:
            geometry = segmentize_exact_array([geometry], DEFAULT_DENSIFY)[0]
        converted = _convert(geometry, plane_to_lonlat, split=True)
        if (
            geometry.area == 0
            and geometry.length == 0
            and isinstance(geometry, (shapely.Polygon, shapely.MultiPolygon))
        ):
            # a region collapsed to a point has nothing to split and no parts to merge: only its longitude is wrapped
            x = shapely.get_x(shapely.centroid(converted))
            if abs(x) > 180.0:
                converted = shapely.transform(converted, lambda c, x=x: c - [360.0 * np.round(x / 360.0), 0.0])
            out[i] = converted
            continue
        if isinstance(converted, shapely.MultiPolygon) and not converted.is_valid:
            # parts that were on both sides of the antimeridian in the plane can share a border after the split
            merged = shapely.union_all(list(converted.geoms))
            converted = merged if merged.is_valid else converted
        out[i] = converted
    return out
