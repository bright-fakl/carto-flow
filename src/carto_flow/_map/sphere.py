"""Geometry of the sphere that has the area of the earth.

Points are unit vectors whose third component is the sine of the authalic latitude, so that areas are those on the
earth. An edge is the shortest path between its two points.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..geo_utils.plane import RADIUS, lonlat_to_plane, plane_to_lonlat
from .plane import following

__all__ = [
    "RADIUS",
    "SPACING",
    "crossing_edges",
    "from_lonlat",
    "interpolate",
    "length",
    "locate",
    "middle",
    "pieces",
    "ring_areas",
    "step",
    "to_lonlat",
]


#: Longest edge in meters of longitude and latitude input that is read as it is given, straight in longitude and
#: latitude; a longer one is the shortest path between its end points.
SPACING = float(np.radians(1.0) * RADIUS)


def pieces(length: NDArray, spacing: float = SPACING) -> NDArray:
    """Into how many pieces an edge of *length* meters is cut so that none is longer than *spacing*.

    A length that exceeds a multiple of *spacing* by no more than rounding, 1e-9 of *spacing*, counts as that multiple:
    an edge of exactly 1 degree stays one piece.
    """
    return np.maximum(np.ceil(length / spacing - 1e-9), 1).astype(np.int64)


def from_lonlat(lonlat: NDArray) -> NDArray:
    """Unit vectors of longitudes and latitudes in degrees (columns)."""
    if not len(lonlat):
        return np.zeros((0, 3))
    z = np.clip(lonlat_to_plane(lonlat)[:, 1] / RADIUS, -1.0, 1.0)
    c = np.sqrt((1.0 - z) * (1.0 + z))
    c[np.abs(lonlat[:, 1]) >= 90.0] = 0.0
    longitude = np.radians(lonlat[:, 0])
    return np.column_stack([c * np.cos(longitude), c * np.sin(longitude), z])


def to_lonlat(points: NDArray) -> NDArray:
    """Longitudes in [-180, 180] and latitudes in degrees of unit vectors."""
    if not len(points):
        return np.zeros((0, 2))
    across = np.hypot(points[:, 0], points[:, 1])
    z = points[:, 2] / np.hypot(across, points[:, 2])
    latitude = plane_to_lonlat(np.column_stack([np.zeros(len(z)), RADIUS * z]))[:, 1]
    # the inverse of the authalic latitude is a series; one correction with the forward conversion makes it exact
    back = lonlat_to_plane(np.column_stack([np.zeros(len(z)), latitude]))[:, 1] / RADIUS
    inner = np.abs(z) < 0.999
    latitude[inner] += np.degrees((z[inner] - back[inner]) / np.sqrt(1.0 - z[inner] ** 2))
    pole = across <= 1e-12
    latitude[pole] = np.copysign(90.0, z[pole])
    return np.column_stack([np.degrees(np.arctan2(points[:, 1], points[:, 0])), latitude])


def _angle(a: NDArray, b: NDArray) -> NDArray:
    return 2.0 * np.arctan2(np.linalg.norm(a - b, axis=1), np.linalg.norm(a + b, axis=1))


def length(a: NDArray, b: NDArray) -> NDArray:
    """Length in meters of the edges from *a* to *b*."""
    return RADIUS * _angle(a, b)


def interpolate(a: NDArray, b: NDArray, t: NDArray) -> NDArray:
    """The points at the fraction *t* of the edges from *a* to *b*, which are not opposite points."""
    t = np.asarray(t, dtype=float)
    angle = _angle(a, b)
    sine = np.sin(angle)
    flat = sine < 1e-12
    sine[flat] = 1.0
    out = (np.sin((1.0 - t) * angle) / sine)[:, None] * a + (np.sin(t * angle) / sine)[:, None] * b
    out[flat] = (a + t[:, None] * (b - a))[flat]
    return out / np.linalg.norm(out, axis=1)[:, None]


def locate(a: NDArray, b: NDArray, q: NDArray) -> tuple[NDArray, NDArray]:
    """For every point *q* the distance, in units of the radius, to the great circle of the edge from *a* to *b*, and
    whether it is between the ends."""
    normal = np.cross(a, b)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    off = np.abs(np.einsum("ij,ij->i", q, normal))
    inside = np.einsum("ij,ij->i", np.cross(a, q), normal) > 0
    inside &= np.einsum("ij,ij->i", np.cross(q, b), normal) > 0
    return off, inside


def middle(a: NDArray, b: NDArray) -> NDArray:
    """The middle of the edges from *a* to *b*."""
    total = a + b
    return total / np.linalg.norm(total, axis=1)[:, None]


def step(points: NDArray, displacement: NDArray) -> NDArray:
    """The points moved by *displacement*, vectors in units of the radius, and put back on the sphere."""
    moved = points + displacement
    return moved / np.linalg.norm(moved, axis=1)[:, None]


def ring_areas(points: NDArray, vertices: NDArray, offsets: NDArray) -> tuple[NDArray, NDArray]:
    """Area in steradians on the left of every ring, up to whole spheres, and the sum of the magnitudes of its terms.

    Ring ``r`` is ``points[vertices[offsets[r]:offsets[r + 1]]]``, without a repeated end point.
    """
    count = np.diff(offsets)
    ring = np.repeat(np.arange(len(count)), count)
    p = points[vertices]
    # A fan of triangles about a point near the ring: the precision then does not depend on the size of the ring.
    reference = np.zeros((len(count), 3))
    for k in range(3):
        reference[:, k] = np.bincount(ring, p[:, k], len(count))
    norm = np.linalg.norm(reference, axis=1)
    balanced = (norm < 1e-3 * count) & (count > 0)
    if balanced.any():
        # vertices spread around the sphere, as on a great circle: the fan is about the side that the ring turns to
        turning = np.cross(p, points[vertices[following(offsets)]])
        side = np.column_stack([np.bincount(ring, turning[:, k], len(count)) for k in range(3)])[balanced]
        size = np.linalg.norm(side, axis=1)
        first = points[vertices[offsets[:-1][balanced]]]
        reference[balanced] = np.where(size[:, None] > 1e-6, side / np.maximum(size, 1e-6)[:, None], first)
        norm[balanced] = 1.0
    reference /= np.where(norm > 0, norm, 1.0)[:, None]
    r = reference[ring]
    a, b = p, points[vertices[following(offsets)]]
    triple = np.einsum("ij,ij->i", r, np.cross(a - r, b - r))
    dots = 1.0 + np.einsum("ij,ij->i", r, a) + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, r)
    term = 2.0 * np.arctan2(triple, dots)
    return np.bincount(ring, term, len(count)), np.bincount(ring, np.abs(term), len(count))


def arcs_cross(a: NDArray, b: NDArray, c: NDArray, d: NDArray) -> NDArray:
    """Whether the shortest paths ``a -> b`` and ``c -> d`` cross, row by row of unit vectors."""
    m, n = np.cross(a, b), np.cross(c, d)
    sides = np.stack([
        -np.einsum("ij,ij->i", m, c),
        np.einsum("ij,ij->i", m, d),
        -np.einsum("ij,ij->i", n, b),
        np.einsum("ij,ij->i", n, a),
    ])
    return np.asarray((sides > 0).all(axis=0) | (sides < 0).all(axis=0))


def crossing_edges(points: NDArray, a: NDArray, b: NDArray) -> NDArray:
    """Pairs ``(k, 2)`` of the edges ``a[i] -> b[i]`` that cross each other, the lower index first."""
    none = np.zeros((0, 2), dtype=np.int64)
    if not len(a):
        return none
    p, q = points[a], points[b]
    centers = 0.5 * (p + q)
    half = 0.5 * np.linalg.norm(q - p, axis=1)
    # Two edges that cross have centers closer than twice the half chord of the longer one, up to the sagitta.
    near = cKDTree(centers).query_ball_point(centers, 2.0 * half + half**2 + 1e-12)
    i = np.repeat(np.arange(len(a)), [len(found) for found in near])
    j = np.concatenate([np.asarray(found, dtype=np.int64) for found in near])
    keep = (half[j] < half[i]) | ((half[j] == half[i]) & (j > i))
    keep &= (a[i] != a[j]) & (a[i] != b[j]) & (b[i] != a[j]) & (b[i] != b[j])
    i, j = i[keep], j[keep]
    crossed = arcs_cross(p[i], q[i], p[j], q[j])
    if not crossed.any():
        return none
    pairs = np.sort(np.column_stack([i[crossed], j[crossed]]), axis=1)
    return pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
