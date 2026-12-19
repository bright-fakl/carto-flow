"""Point input for the symbol layouts.

The layouts read areas, neighbors and land masses from polygons. For point input, each point gets the part of the
boundary that is closer to it than to any other point, and the layouts run on those cells with the points as
positions. On the sphere, closer means a shorter great-circle arc.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from numpy.typing import NDArray

from ...geo_utils.sphere import _unit_vectors, to_lonlat, wrap_longitudes

if TYPE_CHECKING:
    import geopandas as gpd


def is_point_input(gdf: gpd.GeoDataFrame) -> bool:
    """Whether the geometries of *gdf* are points. Raises for a mix of points and other geometries."""
    kinds = shapely.get_type_id(np.asarray(gdf.geometry.values, dtype=object))
    points = kinds == shapely.GeometryType.POINT
    if not points.any():
        return False
    if not points.all():
        raise ValueError(
            f"The input mixes {int(points.sum())} point(s) with {int((~points).sum())} other geometries; "
            "pass either points with a boundary, or polygons."
        )
    return True


def boundary_frame(boundary: Any, crs: Any) -> gpd.GeoDataFrame:
    """The *boundary* argument as a one-row GeoDataFrame in *crs*."""
    import geopandas as gpd_mod

    if isinstance(boundary, gpd_mod.GeoDataFrame):
        boundary = boundary.geometry
    if isinstance(boundary, gpd_mod.GeoSeries):
        if (boundary.crs is None) != (crs is None):
            raise ValueError("boundary and the points must both have a coordinate system, or neither")
        if crs is not None:
            boundary = boundary.to_crs(crs)
        geometry = shapely.union_all(np.asarray(boundary.values, dtype=object))
    else:
        geometry = boundary
    if not isinstance(geometry, shapely.Geometry) or geometry.geom_type not in ("Polygon", "MultiPolygon"):
        kind = getattr(geometry, "geom_type", type(geometry).__name__)
        raise ValueError(f"boundary must be a polygon or multipolygon, got {kind}")
    geometry = shapely.make_valid(geometry)
    if not geometry.area > 0:
        raise ValueError("boundary has no area")
    return gpd_mod.GeoDataFrame(geometry=[geometry], crs=crs)


def points_inside(points: NDArray[np.floating], boundary: shapely.Geometry) -> NDArray[np.bool_]:
    """Which of *points* lie in *boundary* or on its outline. Warns for the others, which are ignored."""
    inside = np.asarray(shapely.intersects_xy(boundary, points[:, 0], points[:, 1]), dtype=bool)
    if not inside.any():
        raise ValueError(f"None of the {len(points)} points lies inside the boundary")
    if not inside.all():
        warnings.warn(
            f"Ignoring {int((~inside).sum())} of {len(points)} points that lie outside the boundary",
            UserWarning,
            stacklevel=4,
        )
    return inside


def lonlat_boundary(boundary: gpd.GeoDataFrame | None) -> shapely.Geometry:
    """The boundary of :func:`boundary_frame` in longitude and latitude from -180 to 180; the whole earth for None."""
    if boundary is None:
        return shapely.box(-180.0, -90.0, 180.0, 90.0)
    if boundary.crs is None:
        raise ValueError("projection='sphere' needs input with a coordinate system")
    lonlat = to_lonlat(boundary) if boundary.crs.is_projected else wrap_longitudes(boundary.to_crs(4326))
    return lonlat.geometry.iloc[0]


def lonlat_points(gdf: gpd.GeoDataFrame) -> NDArray[np.float64]:
    """Longitude from -180 to 180 and latitude of point geometries."""
    lonlat = gdf.geometry.to_crs(4326)
    xy = shapely.get_coordinates(np.asarray(lonlat.values, dtype=object))
    outside = np.abs(xy[:, 0]) > 180.0
    xy[outside, 0] = (xy[outside, 0] + 180.0) % 360.0 - 180.0
    return xy


#: Angle in radians below which two points on the sphere count as being at the same location.
_SAME_LOCATION = 1e-6


def _spiral(seeds: NDArray, step: float) -> NDArray[np.float64]:
    """Offsets in the plane that move repeated rows of *seeds* (equal within *step*) apart on a small spiral."""
    _, inverse = np.unique(np.round(seeds / step), axis=0, return_inverse=True)
    out = np.zeros((len(seeds), 2))
    seen: dict[int, int] = {}
    for i, key in enumerate(np.asarray(inverse).ravel().tolist()):
        k = seen.get(key, 0)
        seen[key] = k + 1
        if k:
            angle = 2.399963229728653 * k
            out[i] = 4 * step * np.sqrt(k) * np.array([np.cos(angle), np.sin(angle)])
    return out


def point_cells_on_sphere(points: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closest to each of *points* by great-circle distance, in the order of the points.

    Points and boundary are in longitude and latitude. The edges between two cells are great circles.
    """
    from ...voronoi_cartogram.sphere import _cells

    if len(points) == 1:
        if boundary.area >= 360.0 * 180.0:
            raise ValueError("One point with the whole earth as boundary would get all of it; pass a boundary")
        return [boundary]
    vectors = _unit_vectors(points[:, 0], points[:, 1])
    offsets = _spiral(vectors, _SAME_LOCATION)
    repeated = offsets.any(axis=1)
    if repeated.any():
        # two directions along the sphere at every repeated point
        axis = np.where(np.abs(vectors[repeated, 2:]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
        east = np.cross(axis, vectors[repeated])
        east /= np.linalg.norm(east, axis=1, keepdims=True)
        north = np.cross(vectors[repeated], east)
        vectors[repeated] += offsets[repeated, :1] * east + offsets[repeated, 1:] * north
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    shapely.prepare(boundary)
    return _cells(vectors, np.zeros(len(points)), boundary, derivative=False)[0]


def point_cells(points: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closest to each of *points*, in the order of the points.

    The points lie in the boundary (see :func:`points_inside`). Points at the same location get neighboring cells.
    """
    n = len(points)
    minx, miny, maxx, maxy = boundary.bounds
    extent = max(maxx - minx, maxy - miny)
    eps = 1e-6 * extent

    # Coincident seeds have no Voronoi cells of their own: spread each repeat on a small spiral.
    seeds = points + _spiral(np.asarray(points, dtype=float), eps)

    if n == 1:
        return [boundary]
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(seeds), extend_to=boundary, ordered=True))
    clipped = shapely.make_valid(shapely.intersection(cells, boundary))
    out = []
    for cell in clipped:
        parts = [p for p in shapely.get_parts(cell) if p.geom_type == "Polygon" and p.area > 0]
        out.append(shapely.union_all(parts))
    return out
