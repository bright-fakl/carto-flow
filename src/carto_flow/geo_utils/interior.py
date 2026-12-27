"""
Points of geometries that depend on their shapes only, not on where their vertices are.

``shapely.point_on_surface`` (GEOS ``representative_point``) places its scan line between the two vertices nearest to
the middle of the geometry, so the same shape with more points along its edges gives another point.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

#: Heights of the scan line, as shares of the height of the part; the later ones serve where an edge runs along the line.
_HEIGHTS = (0.5, 0.5009765625, 0.4990234375, 0.25, 0.75)
# Areas or lengths within this share of the largest count as equal to it, so that rounding does not choose between them.
_EQUAL = 1e-9


def interior_point(geometry: Any) -> shapely.Point:
    """A point inside *geometry*, the same for every way of placing vertices along its edges.

    It is the middle of the longest stretch of a horizontal line through the middle of the largest polygon. A geometry
    without area gives its centroid.
    """
    parts = shapely.get_parts(geometry)
    areas = shapely.area(parts)
    if not len(parts) or not areas.max() > 0:
        return shapely.centroid(geometry)
    part = parts[np.argmax(areas >= (1 - _EQUAL) * areas.max())]
    west, south, east, north = part.bounds
    pad = east - west
    for height in _HEIGHTS:
        y = south + height * (north - south)
        line = shapely.LineString([(west - pad, y), (east + pad, y)])
        pieces = shapely.get_parts(shapely.line_merge(shapely.intersection(line, part)))
        lengths = shapely.length(pieces)
        if not len(pieces) or not lengths.max() > 0:
            continue
        longest = pieces[lengths >= (1 - _EQUAL) * lengths.max()]
        x = min(shapely.bounds(longest)[:, [0, 2]].tolist())
        point = shapely.Point((x[0] + x[1]) / 2, y)
        # on an edge that runs along the line, the middle is on the boundary
        if shapely.distance(part.boundary, point) > _EQUAL * pad:
            return point
    return part.representative_point()  # a part too thin for any of the lines


def central_points(geometries: Any) -> NDArray[np.float64]:
    """For every geometry its area centroid, or :func:`interior_point` where the centroid lies outside it."""
    geometries = np.asarray(geometries, dtype=object)
    points = shapely.centroid(geometries)
    for i in np.flatnonzero(~shapely.contains(geometries, points)):
        points[i] = interior_point(geometries[i])
    return shapely.get_coordinates(points)
