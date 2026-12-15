"""
Compaction of data that covers the earth (``compact_coverage(..., projection="sphere")``).

Each landmass, the polygons that touch one another, is compacted in its own Lambert azimuthal equal-area projection
centered on it, and converted back to longitude and latitude. A region with parts on several landmasses, such as a
country with territories on another continent, has each part compacted with its landmass.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..geo_utils.densify import segmentize_exact_array
from ..geo_utils.local import _forward, _inverse
from ..geo_utils.sphere import (
    DEFAULT_DENSIFY,
    _central_point,
    _convert,
    _ellipsoid_area,
    ellipsoid_parameters,
    geodesic_area,
)
from .engine import compact

#: A polygon that touches no other and is smaller than this share of its region is left as it is.
_SMALL_PART = 0.01
# Grid (meters) that the vertices of a landmass are put on, so that borders stay shared after the seam is joined.
_GRID = 1.0


def _landmasses(parts: NDArray) -> NDArray:
    """A label per polygon in longitude and latitude; polygons that touch, also across longitude 180, share one."""
    tree = shapely.STRtree(parts)
    first, second = tree.query(parts, predicate="intersects")
    pairs = [(first, second)]
    for shift in (-360.0, 360.0):
        moved = shapely.transform(parts, lambda c, shift=shift: c + np.array([shift, 0.0]))
        pairs.append(tuple(tree.query(moved, predicate="intersects")))
    rows = np.concatenate([p[0] for p in pairs])
    columns = np.concatenate([p[1] for p in pairs])
    graph = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(parts), len(parts)))
    return connected_components(graph, directed=False)[1]


def compact_landmasses(
    lonlat: Any, values: NDArray | None, parameters: tuple[float, float, float, float, bool, float]
) -> tuple[list, NDArray, NDArray]:
    """Compact a coverage in longitude and latitude, landmass by landmass.

    Parameters
    ----------
    lonlat : GeoDataFrame
        Polygons and multipolygons in longitude and latitude.
    values : array or None
        What the areas are made proportional to; None keeps every area.
    parameters : tuple
        Strength, coast weight, cost of a shared border, release, whether land connections may be split, coast floor.

    Returns
    -------
    geometries : list
        One geometry per row, in longitude and latitude.
    wanted : array
        Target area of every row in square meters.
    errors : array
        Relative deviation of every row from its target area.
    """
    shape = ellipsoid_parameters(lonlat.crs)
    parts, region = shapely.get_parts(np.asarray(lonlat.geometry.values, dtype=object), return_index=True)
    label = _landmasses(parts)
    sizes = shapely.area(parts) * np.cos(np.radians(shapely.get_y(shapely.centroid(parts))))
    areas_on_earth = np.bincount(label, weights=geodesic_area(parts, lonlat.crs))
    for landmass in np.flatnonzero(areas_on_earth > _ellipsoid_area(lonlat.crs.get_geod()) / 2.0):
        rows = lonlat.index[np.unique(region[label == landmass])].tolist()
        raise ValueError(
            f"projection='sphere': the touching regions of rows {rows[:10]!r} cover more than half of the earth, which "
            "no projection centered on them can hold. Project the data first, for example with "
            "gdf.to_crs(equal_area_crs()), and compact it in that plane."
        )
    n = len(lonlat)

    # project every landmass; a piece is what one region has on one landmass
    pieces: list[tuple[int, pyproj.Proj, Any]] = []  # region, projection, geometry
    groups: list[list[int]] = []
    for landmass in np.unique(label):
        members = np.flatnonzero(label == landmass)
        center = _central_point(parts[members])
        projection = pyproj.Proj(f"+proj=laea +lon_0={center[0]!r} +lat_0={center[1]!r} {shape}")
        group = []
        for row in np.unique(region[members]):
            own = parts[members[region[members] == row]]
            projected = _forward(shapely.multipolygons(own) if len(own) > 1 else own[0], projection)
            projected = shapely.set_precision(projected, _GRID)
            group.append(len(pieces))
            pieces.append((int(row), projection, projected))
        groups.append(group)

    areas = np.array([piece[2].area for piece in pieces])
    rows = np.array([piece[0] for piece in pieces])
    of_region = np.bincount(rows, weights=areas, minlength=n)
    wanted = of_region if values is None else values / values.sum() * of_region.sum()
    targets = areas * wanted[rows] / of_region[rows]

    total = np.bincount(region, weights=sizes, minlength=n)
    alone = np.bincount(label)[label] == 1
    small = {int(label[i]) for i in np.flatnonzero(alone & (sizes < _SMALL_PART * total[region]))}

    results = [piece[2] for piece in pieces]
    for landmass, group in zip(np.unique(label), groups, strict=True):
        if int(landmass) in small and values is None:
            continue
        strength, coast_weight, cost, release, allow_split, coast_floor = parameters
        compacted = compact(
            [pieces[i][2] for i in group],
            targets[group],
            strength,
            coast_weight,
            cost,
            release,
            allow_split,
            coast_floor,
        )
        for i, geometry in zip(group, compacted.geometries, strict=True):
            results[i] = geometry

    errors = np.abs(
        np.bincount(rows, weights=shapely.area(np.asarray(results, dtype=object)), minlength=n) / wanted - 1
    )
    back = [
        _convert(segmentize_exact_array([geometry], DEFAULT_DENSIFY)[0], _inverse(projection), split=True)
        for geometry, (_, projection, _) in zip(results, pieces, strict=True)
    ]
    out = []
    for row in range(n):
        mine = [back[i] for i in np.flatnonzero(rows == row)]
        out.append(mine[0] if len(mine) == 1 else shapely.union_all(mine))
        if len(mine) > 1:  # pieces of two landmasses that came to overlap lose the area they share
            errors[row] = max(errors[row], 1.0 - out[-1].area / shapely.area(mine).sum())
    return out, wanted, errors
