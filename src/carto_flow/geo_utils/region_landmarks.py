"""
Landmarks of regions in longitude and latitude, moved region by region.

On the sphere a landmark is moved in the projection of its own region. This module finds the region of every landmark
part and puts the parts of a landmark back together.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

from .interior import interior_point

__all__ = ["map_by_region"]


def map_by_region(
    landmarks: Sequence[Any], regions: Sequence[Any], move: Callable[[int, list[Any]], Sequence[Any]]
) -> NDArray[np.object_]:
    """The ``landmarks``, with what lies in a region moved by ``move``.

    ``landmarks`` and ``regions`` are in longitude and latitude; longitudes of either may continue beyond ±180. A point
    belongs to the region that contains it, and a part of a polygon to the region that contains the part's
    interior point (see :func:`~carto_flow.geo_utils.interior.interior_point`). ``move(i, shapes)`` returns the new shapes of the landmarks of region ``i``; a shape holds
    all parts that one landmark has in that region. What lies outside all regions stays where it is.
    """
    tree = shapely.STRtree(np.asarray(list(regions), dtype=object))

    def owner_of(point: Any) -> int:
        turns = [shapely.Point(point.x + turn, point.y) for turn in (-360.0, 0.0, 360.0)]
        hits = tree.query(turns, predicate="intersects")[1]
        return int(hits.min()) if len(hits) else -1

    geometries = np.asarray(list(landmarks), dtype=object)
    owned: dict[int, dict[int, list]] = {}  # region -> landmark -> parts
    outside: dict[int, list] = {}
    for n, geometry in enumerate(geometries):
        for part in shapely.get_parts(geometry):
            k = owner_of(interior_point(part))
            if k < 0:
                outside.setdefault(n, []).append(part)
            else:
                owned.setdefault(k, {}).setdefault(n, []).append(part)

    moved: dict[int, list] = {}
    for k, of_region in owned.items():
        shapes = [parts[0] if len(parts) == 1 else shapely.multipolygons(parts) for parts in of_region.values()]
        for n, shape in zip(of_region, move(k, shapes), strict=True):
            moved.setdefault(n, []).append(shape)

    out = geometries.copy()
    for n, shapes in moved.items():
        shapes = shapes + outside.get(n, [])
        if len(shapes) == 1:
            out[n] = shapes[0]
        else:
            out[n] = shapely.union_all(shapely.make_valid(np.asarray(shapes, dtype=object)))
    return out
