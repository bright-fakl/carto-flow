"""Vertices added along edges, the same on both sides of a border that two polygons share."""

import numpy as np
import shapely
from shapely.geometry import LinearRing, LineString, MultiLineString, MultiPolygon, Polygon


def _densify_coords(coords: np.ndarray, max_segment_length: float) -> np.ndarray:
    """Insert vertices along a coordinate sequence, independent of direction.

    Each segment is split into ``ceil(length / max_segment_length)`` equal
    parts, like ``shapely.segmentize``. Unlike ``shapely.segmentize``, the
    inserted points are computed from a *canonical* segment orientation (the
    lexicographically smaller endpoint first), so a segment and its reverse
    yield bit-for-bit identical points. That is what keeps an edge shared by
    two polygons identical on both sides after densification.

    Parameters
    ----------
    coords :
        ``(n, 2)`` array of coordinates.
    max_segment_length :
        Maximum segment length, in the coordinates' units.

    Returns
    -------
    numpy.ndarray
        ``(m, 2)`` array with ``m >= n``; the input vertices are preserved
        unchanged and in order.
    """
    if len(coords) < 2:
        return coords

    start = coords[:-1]
    end = coords[1:]

    # Canonical orientation: lexicographically smaller endpoint first.
    swap = (start[:, 0] > end[:, 0]) | ((start[:, 0] == end[:, 0]) & (start[:, 1] > end[:, 1]))
    a = np.where(swap[:, None], end, start)
    b = np.where(swap[:, None], start, end)

    lengths = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
    n_parts = np.maximum(np.ceil(lengths / max_segment_length).astype(np.int64), 1)

    if not np.any(n_parts > 1):
        return coords

    # One output point per part (the part's start), plus the final vertex.
    seg_index = np.repeat(np.arange(len(n_parts)), n_parts)
    offsets = np.concatenate([[0], np.cumsum(n_parts)[:-1]])
    k = np.arange(len(seg_index)) - offsets[seg_index]

    # Parameter measured along the canonical direction, as an exact integer
    # ratio on both sides: traversing the segment the other way turns index
    # ``k`` into ``n - k``, and ``(n - k) / n`` is computed identically there.
    k_canonical = np.where(swap[seg_index], n_parts[seg_index] - k, k)
    t_canonical = k_canonical / n_parts[seg_index]

    points = a[seg_index] + (b[seg_index] - a[seg_index]) * t_canonical[:, None]
    # Keep original vertices exactly: t == 0 rounds to the segment start, but
    # the canonical form may evaluate it as ``a + (b - a) * 1.0``.
    points[k == 0] = start[seg_index[k == 0]]

    return np.vstack([points, coords[-1]])


def _segmentize_exact(geom, max_segment_length: float):
    """Direction-independent replacement for ``shapely.segmentize``.

    Supports (Multi)Polygon, (Multi)LineString and LinearRing; any other
    geometry is returned unchanged.
    """
    if geom is None or geom.is_empty:
        return geom

    gtype = geom.geom_type

    if gtype == "Polygon":
        shell = _densify_coords(np.asarray(geom.exterior.coords), max_segment_length)
        holes = [_densify_coords(np.asarray(r.coords), max_segment_length) for r in geom.interiors]
        return Polygon(shell, holes)
    if gtype == "LinearRing":
        return LinearRing(_densify_coords(np.asarray(geom.coords), max_segment_length))
    if gtype == "LineString":
        return LineString(_densify_coords(np.asarray(geom.coords), max_segment_length))
    if gtype == "MultiPolygon":
        return MultiPolygon([_segmentize_exact(p, max_segment_length) for p in geom.geoms])
    if gtype == "MultiLineString":
        return MultiLineString([_segmentize_exact(p, max_segment_length) for p in geom.geoms])
    if gtype == "GeometryCollection":
        return shapely.geometry.GeometryCollection([_segmentize_exact(p, max_segment_length) for p in geom.geoms])
    return geom


def segmentize_exact_array(geoms, max_segment_length: float) -> np.ndarray:
    """Apply :func:`_segmentize_exact` to an array of geometries."""
    return np.array([_segmentize_exact(g, max_segment_length) for g in geoms], dtype=object)
