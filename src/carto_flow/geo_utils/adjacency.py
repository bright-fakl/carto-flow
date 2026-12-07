"""
Shared adjacency computation utilities for polygon geometries.

Works directly with shapely geometry objects (no geopandas dependency),
making it reusable across submodules.

Functions
---------
find_adjacent_pairs
    Find adjacent geometry pairs for an absolute distance tolerance.
find_bordering_pairs
    Find geometry pairs that share a border of a minimum length.

Examples
--------
>>> from shapely.geometry import box
>>> from carto_flow.geo_utils.adjacency import find_adjacent_pairs
>>>
>>> geometries = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 5, 6, 6)]
>>> pairs = find_adjacent_pairs(geometries)
>>> # Returns [(0, 1, 1.0)] — only the first two boxes touch
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely import STRtree

__all__ = ["find_adjacent_pairs", "find_bordering_pairs"]


def find_adjacent_pairs(
    geometries: list,
    distance_tolerance: float | None = None,
    min_shared_length: float | None = None,
) -> list[tuple[int, int, float]]:
    """Find adjacent geometry pairs, with lengths in coordinate units.

    Two geometries are adjacent when their boundaries run alongside each other
    within ``distance_tolerance`` for more than ``distance_tolerance``. This is
    :func:`find_bordering_pairs` with the buffer width and the minimum length
    given as absolute values.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Polygon geometries to test for adjacency.
    distance_tolerance : float, optional
        Largest gap between two boundaries that still counts as contact, and
        the length that the shared border must exceed. If None, 0.1 % of the
        mean of ``sqrt(area)`` of the geometries.
    min_shared_length : float, optional
        Minimum shared border length for a pair to be returned, if larger
        than ``distance_tolerance``. ``None`` = no extra filter.

    Returns
    -------
    list[tuple[int, int, float]]
        ``(i, j, shared_length)`` for each adjacent pair with ``i < j``, in
        increasing order of ``i`` then ``j``.
    """
    if len(geometries) < 2:
        return []
    if distance_tolerance is None:
        distance_tolerance = 0.001 * float(np.mean([np.sqrt(max(g.area, 0.0)) for g in geometries]))
    if distance_tolerance <= 0:
        return []
    minimum = distance_tolerance if min_shared_length is None else max(distance_tolerance, min_shared_length)
    return find_bordering_pairs(geometries, tile_size=distance_tolerance, buffer_fraction=1.0, min_length=minimum)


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
    tile_size: float | None = None,
    buffer_fraction: float = 0.01,
    min_length_fraction: float | None = None,
    min_length: float | None = None,
) -> list[tuple[int, int, float]]:
    """Find geometry pairs that share a border of a minimum length.

    Two geometries are neighbors when their boundaries run alongside each
    other for more than a minimum length. The shared length of a pair is
    measured twice: as the length of the boundary of ``a`` that lies within a
    thin buffer of the boundary of ``b``, and the reverse. The mean of both
    is the shared border length. Unlike a distance tolerance, this separates
    regions that border each other from regions that only come close (across
    a strait) or that touch at a corner.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Polygon geometries to test.
    tile_size : float, optional
        Reference length for the buffer and the minimum length. Default: the
        diameter of a circle with the mean area of the geometries.
    buffer_fraction : float
        Buffer distance around each boundary, as a fraction of *tile_size*.
        Default: 0.01.
    min_length_fraction : float, optional
        A pair is returned when its shared border length exceeds this
        fraction of *tile_size*. Default: 0.05 when *min_length* is not given.
    min_length : float, optional
        Minimum shared border length in coordinate units, instead of a
        fraction of *tile_size*. Cannot be combined with *min_length_fraction*.

    Returns
    -------
    list[tuple[int, int, float]]
        ``(i, j, shared_length)`` for each neighboring pair with ``i < j``,
        in increasing order of ``i`` then ``j``.
    """
    if min_length is not None and min_length_fraction is not None:
        raise ValueError("give min_length or min_length_fraction, not both")
    n = len(geometries)
    if n < 2:
        return []
    geoms = shapely.make_valid(np.asarray(geometries, dtype=object))
    if tile_size is None:
        mean_area = float(np.mean(shapely.area(geoms)))
        tile_size = 2.0 * float(np.sqrt(max(mean_area, 0.0) / np.pi))
    if tile_size <= 0:
        return []
    width = buffer_fraction * tile_size
    if min_length is None:
        min_length = (0.05 if min_length_fraction is None else min_length_fraction) * tile_size

    boundaries = np.array([_boundary(g) for g in geoms], dtype=object)
    zones = _threaded(lambda i: shapely.buffer(boundaries[i], width), n)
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
