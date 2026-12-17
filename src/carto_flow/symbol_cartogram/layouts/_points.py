"""Point input for the symbol layouts.

The layouts read areas, neighbors and land masses from polygons. For point input, each point gets the part of the
boundary that is closer to it than to any other point, and the layouts run on those cells with the points as
positions.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from numpy.typing import NDArray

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


def point_cells(points: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closest to each of *points*, in the order of the points.

    The points lie in the boundary (see :func:`points_inside`). Points at the same location get neighboring cells.
    """
    n = len(points)
    minx, miny, maxx, maxy = boundary.bounds
    extent = max(maxx - minx, maxy - miny)
    eps = 1e-6 * extent

    seeds = np.array(points, dtype=float)

    # Coincident seeds have no Voronoi cells of their own: spread each repeat on a small spiral.
    _, inverse = np.unique(np.round(seeds / eps), axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    seen: dict[int, int] = {}
    for i, key in enumerate(inverse.tolist()):
        k = seen.get(key, 0)
        seen[key] = k + 1
        if k:
            angle = 2.399963229728653 * k
            seeds[i] += 4 * eps * np.sqrt(k) * np.array([np.cos(angle), np.sin(angle)])

    if n == 1:
        return [boundary]
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(seeds), extend_to=boundary, ordered=True))
    clipped = shapely.make_valid(shapely.intersection(cells, boundary))
    out = []
    for cell in clipped:
        parts = [p for p in shapely.get_parts(cell) if p.geom_type == "Polygon" and p.area > 0]
        out.append(shapely.union_all(parts))
    return out
