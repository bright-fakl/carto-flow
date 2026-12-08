"""
Shared adjacency computation utilities for polygon geometries.

Works directly with shapely geometry objects (no geopandas dependency),
making it reusable across submodules.

Functions
---------
find_bordering_pairs
    Find geometry pairs whose boundaries run alongside each other for a minimum length.
mean_region_diameter
    Diameter of the circle with the mean area of the geometries.
contact_tolerance
    Default buffer and minimum length for polygons that share edges exactly.

Examples
--------
>>> from shapely.geometry import box
>>> from carto_flow.geo_utils.adjacency import find_bordering_pairs
>>>
>>> geometries = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)]
>>> pairs = find_bordering_pairs(geometries, buffer=0.01, min_length=0.05)
>>> [(i, j) for i, j, _ in pairs]  # only the first two boxes border each other
[(0, 1)]
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import STRtree

__all__ = ["contact_tolerance", "find_bordering_pairs", "mean_region_diameter"]


def mean_region_diameter(geometries: list) -> float:
    """Diameter of the circle with the mean area of the geometries, in coordinate units."""
    if len(geometries) == 0:
        return 0.0
    mean_area = float(np.mean(shapely.area(np.asarray(geometries, dtype=object))))
    return 2.0 * float(np.sqrt(max(mean_area, 0.0) / np.pi))


def contact_tolerance(geometries: list) -> float:
    """Buffer and minimum border length for polygons that share edges exactly.

    0.1 % of the mean of ``sqrt(area)`` of the geometries, in coordinate units.
    """
    if len(geometries) == 0:
        return 0.0
    return 0.001 * float(np.mean([np.sqrt(max(g.area, 0.0)) for g in geometries]))


def _boundary(geometry) -> shapely.Geometry:
    """Boundary of a geometry; a point is its own boundary; for a collection, the boundaries of its polygons and its lines."""
    if shapely.get_dimensions(geometry) == 0:
        return geometry
    if shapely.get_type_id(geometry) != 7:  # not a GeometryCollection
        return shapely.boundary(geometry)
    parts = [shapely.boundary(p) if shapely.get_dimensions(p) == 2 else p for p in shapely.get_parts(geometry)]
    return shapely.union_all([p for p in parts if shapely.get_dimensions(p) == 1])


def _threaded(evaluate: Callable[[NDArray[np.intp]], NDArray], n: int) -> NDArray:
    """``evaluate(range(n))``, in slices side by side on threads; shapely releases the interpreter lock."""
    with ThreadPoolExecutor() as pool:
        slices = np.array_split(np.arange(n), min(n, 32))
        return np.concatenate(list(pool.map(evaluate, slices)))


def find_bordering_pairs(
    geometries: list,
    buffer: float,
    min_length: float,
) -> list[tuple[int, int, float]]:
    """Find geometry pairs whose boundaries run alongside each other for a minimum length.

    The shared length of a pair is measured twice: as the length of the
    boundary of ``a`` that lies within ``buffer`` of the boundary of ``b``, and
    the reverse. The mean of both is the shared border length, and a pair is
    returned when it exceeds ``min_length``. Regions that only touch at a
    corner or come close across a strait share a border shorter than a
    suitable ``min_length``.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Polygon geometries to test.
    buffer : float
        Distance, in coordinate units, within which two boundaries count as
        running alongside each other. Gaps up to this width are bridged. If
        not positive, no pair is returned.
    min_length : float
        A pair is returned when its shared border length, in coordinate
        units, exceeds this value.

    Returns
    -------
    list[tuple[int, int, float]]
        ``(i, j, shared_length)`` for each neighboring pair with ``i < j``,
        in increasing order of ``i`` then ``j``.
    """
    n = len(geometries)
    if n < 2 or buffer <= 0:
        return []
    geoms = shapely.make_valid(np.asarray(geometries, dtype=object))

    boundaries = np.array([_boundary(g) for g in geoms], dtype=object)
    zones = _threaded(lambda i: shapely.buffer(boundaries[i], buffer), n)
    tree = STRtree(zones)
    left, right = tree.query(zones, predicate="intersects")
    keep = left < right
    left, right = left[keep], right[keep]
    if len(left) == 0:
        return []
    forward = _threaded(lambda i: shapely.length(shapely.intersection(boundaries[left[i]], zones[right[i]])), len(left))
    backward = _threaded(
        lambda i: shapely.length(shapely.intersection(boundaries[right[i]], zones[left[i]])), len(left)
    )
    # a geometry without boundary length (a point) is measured by the other direction only
    shared = 0.5 * (forward + backward)
    shared = np.where(shapely.length(boundaries[left]) == 0, backward, shared)
    shared = np.where(shapely.length(boundaries[right]) == 0, forward, shared)
    order = np.lexsort((right, left))
    return [(int(left[k]), int(right[k]), float(shared[k])) for k in order if shared[k] > min_length]
