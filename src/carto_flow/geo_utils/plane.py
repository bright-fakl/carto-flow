"""The cylindrical equal-area plane of the sphere that has the area of the earth.

``x = R * longitude`` and ``y = R * sin(authalic latitude)``: a rectangle of width ``2 pi R`` and height ``2 R`` whose
areas are the areas on the earth. A region around a pole is closed along the pole line.
"""

from __future__ import annotations

import functools
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .densify import segmentize_exact_array
from .sphere import DEFAULT_DENSIFY, _convert, to_lonlat

if TYPE_CHECKING:
    import geopandas as gpd

    from .._map import Map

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


def to_plane(gdf: gpd.GeoDataFrame, option: str = "projection='sphere'", check: bool = False) -> gpd.GeoDataFrame:
    """The regions in the plane of the sphere domain, read as the internal map of the sphere.

    Longitude and latitude edges are shortest paths, and those longer than 1 degree get points along them. Projected
    input gets a point every 25 km along its straight edges. Polygons that are cut at longitude 180 or along a pole line
    are joined, and a ring around a pole is closed along it. A ring keeps a continuous ``x``, so a polygon can reach
    beyond the edges of the plane. Where edges of a polygon that is valid in *gdf* would cross in the plane, more points
    are added on them (see :func:`~carto_flow._map.read.read`). With *check*, a ``ValueError`` names the rows whose
    edges cross with any number of points. *option* is how the error messages name the request.
    """
    return read_to_plane(gdf, option, check)[0]


def read_to_plane(
    gdf: gpd.GeoDataFrame, option: str = "projection='sphere'", check: bool = False
) -> tuple[gpd.GeoDataFrame, Map | None]:
    """:func:`to_plane`, with the map of the sphere that was read, one region per row.

    The map is None where a row is not a polygon; :func:`to_plane` keeps such a row for the check of the input to name.
    """
    from .._map import SPHERE, cylinder, read

    if gdf.crs is None:
        raise ValueError(f"{option} needs input with a coordinate system")
    projected = gdf.crs.is_projected
    given = gdf if projected else gdf.to_crs(_WGS84)
    geometries = np.asarray(given.geometry.values, dtype=object)
    if not projected:
        _check_rings(geometries, gdf.index, option)

    present = ~(shapely.is_missing(geometries) | shapely.is_empty(geometries))
    polygonal = present & np.isin(shapely.get_type_id(geometries), (3, 6))
    map_ = read(given[polygonal], SPHERE) if polygonal.any() else None
    if check and map_ is not None and len(map_.tangled):
        rows = gdf.index[polygonal][map_.tangled].tolist()
        raise ValueError(
            f"invalid input: rows {rows[:10]!r} have edges that do not meet as given but cross each other when read "
            "as shortest paths on the sphere. Add points along the edges as they are meant, for example with "
            "carto_flow.geo_utils.densify_coverage."
        )
    if check and map_ is not None and len(map_.overlapping):
        rows = gdf.index[polygonal][map_.overlapping].tolist()
        warnings.warn(
            f"rows {rows[:10]!r}{' and others' if len(rows) > 10 else ''} have borders that cross each other when read "
            "as shortest paths on the sphere, although they do not meet as given, so that these regions overlap "
            "slightly. Neighbors need the same points on a shared border.",
            UserWarning,
            stacklevel=3,
        )
    out = geometries.copy()
    # a region collapsed to a point has no rings to join and stays as it is, as does a row that is not a polygon
    collapsed = present & (shapely.area(geometries) == 0)
    if collapsed.any():
        lonlat = np.asarray((to_lonlat(given[collapsed]) if projected else given[collapsed]).geometry.values)
        out[collapsed] = [shapely.transform(g, lonlat_to_plane) for g in lonlat]
    whole = polygonal & ~collapsed
    if whole.any():
        assert map_ is not None  # noqa: S101
        rings = cylinder.from_map(map_)
        xy = cylinder.from_unit(rings.points)[rings.layout.vertex]
        first = xy[rings.layout.ring_offsets[:-1], 0]
        polygons = cylinder.polygons(rings, cylinder.unroll(xy, rings.layout.ring_offsets, first), first)
        out[whole] = np.asarray(polygons, dtype=object)[~collapsed[polygonal]]

    result = gdf.copy()
    name = gdf.geometry.name
    result[name] = type(gdf.geometry)(out, index=gdf.index, crs=gdf.crs)
    return result.set_crs(plane_crs(), allow_override=True), map_ if polygonal.all() else None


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


def from_plane(geometries: Any, shortest: bool = False) -> NDArray[np.object_]:
    """Longitude and latitude of geometries in the plane, split at the antimeridian.

    Points are added along the edges every 25 km first: along the straight line in the plane, or with *shortest* along
    the shortest path on the sphere.
    """
    out = np.empty(len(geometries), dtype=object)
    for i, geometry in enumerate(geometries):
        if geometry is None or geometry.is_empty:
            out[i] = geometry
            continue
        if geometry.area > 0 or geometry.length > 0:
            geometry = (
                _along_shortest_paths(geometry)
                if shortest and geometry.area > 0
                else segmentize_exact_array([geometry], DEFAULT_DENSIFY)[0]
            )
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


def _along_shortest_paths(geometry: Any) -> Any:
    """Polygons with points every 25 km (measured in the plane) on the shortest paths of their edges. Edges along a pole
    line, and those across half the plane or more, stay straight.
    """

    def ring(line: Any) -> NDArray:
        xy = shapely.get_coordinates(line)
        a, b = xy[:-1], xy[1:]
        pieces = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / DEFAULT_DENSIFY), 1).astype(np.int64)
        edge = np.repeat(np.arange(len(a)), pieces)
        k = np.arange(len(edge)) - (np.cumsum(pieces) - pieces)[edge]
        # every edge from its lower end, so that the two polygons of a border get the same points to the last bit
        swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        low, high = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
        t = np.where(swap[edge], pieces[edge] - k, k) / pieces[edge]
        out = low[edge] + t[:, None] * (high[edge] - low[edge])
        pole = np.abs(xy[:, 1]) >= RADIUS * (1.0 - 1e-12)
        curved = (np.abs(b[:, 0] - a[:, 0]) < np.pi * RADIUS) & ~(pole[:-1] & pole[1:])
        added = curved[edge] & (k > 0)
        if added.any():
            e = edge[added]
            moved = from_unit(sphere.interpolate(to_unit(low[e]), to_unit(high[e]), t[added]))
            turn = 2.0 * np.pi * RADIUS
            moved[:, 0] += turn * np.round((out[added, 0] - moved[:, 0]) / turn)
            out[added] = moved
        out[k == 0] = a
        return np.vstack([out, xy[-1:]])

    from .._map import sphere
    from .._map.cylinder import from_unit, to_unit

    parts = [shapely.Polygon(ring(p.exterior), [ring(h) for h in p.interiors]) for p in shapely.get_parts(geometry)]
    return parts[0] if isinstance(geometry, shapely.Polygon) else shapely.MultiPolygon(parts)
