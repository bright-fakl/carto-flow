"""Compiled loops of the Voronoi cells on the sphere. All points are unit vectors."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray


@njit(cache=True, parallel=True)
def owners(samples: NDArray, scaled: NDArray) -> NDArray:
    """For every sample the row of *scaled* with the largest dot product."""
    out = np.empty(len(samples), dtype=np.int64)
    for s in prange(len(samples)):
        x, y, z = samples[s, 0], samples[s, 1], samples[s, 2]
        best = -np.inf
        which = 0
        for j in range(len(scaled)):
            value = x * scaled[j, 0] + y * scaled[j, 1] + z * scaled[j, 2]
            if value > best:
                best = value
                which = j
        out[s] = which
    return out


@njit(cache=True)
def clip_cell(normals: NDArray) -> tuple[NDArray, NDArray]:
    """The eight triangles of the sphere, each clipped by the half spaces of *normals*.

    Returns the vertices of the pieces and their number per triangle; a triangle outside the cell has fewer than 3.
    """
    room = 3 + 2 * len(normals)
    pieces = np.zeros((8, room, 3))
    counts = np.zeros(8, dtype=np.int64)
    polygon = np.empty((room, 3))
    clipped = np.empty((room, 3))
    side = np.empty(room)
    for octant in range(8):
        east = -0.5 * math.pi * (2 - octant // 2)
        polygon[0, 0], polygon[0, 1], polygon[0, 2] = math.cos(east), math.sin(east), 0.0
        polygon[1, 0], polygon[1, 1], polygon[1, 2] = (
            math.cos(east + 0.5 * math.pi),
            math.sin(east + 0.5 * math.pi),
            0.0,
        )
        polygon[2, 0], polygon[2, 1], polygon[2, 2] = 0.0, 0.0, -1.0 if octant % 2 == 0 else 1.0
        size = 3
        for h in range(len(normals)):
            outside = False
            for k in range(size):
                side[k] = polygon[k, 0] * normals[h, 0] + polygon[k, 1] * normals[h, 1] + polygon[k, 2] * normals[h, 2]
                outside = outside or side[k] < 0
            if not outside:
                continue
            new = 0
            for k in range(size):
                following = (k + 1) % size
                da, db = side[k], side[following]
                if da >= 0:
                    clipped[new] = polygon[k]
                    new += 1
                if (da >= 0) != (db >= 0):
                    f = da / (da - db)
                    x = polygon[k, 0] + f * (polygon[following, 0] - polygon[k, 0])
                    y = polygon[k, 1] + f * (polygon[following, 1] - polygon[k, 1])
                    z = polygon[k, 2] + f * (polygon[following, 2] - polygon[k, 2])
                    length = math.sqrt(x * x + y * y + z * z)
                    clipped[new, 0], clipped[new, 1], clipped[new, 2] = x / length, y / length, z / length
                    new += 1
            polygon, clipped = clipped, polygon
            size = new
            if size < 3:
                break
        counts[octant] = size
        pieces[octant, :size] = polygon[:size]
    return pieces, counts


@njit(cache=True)
def _angle(a: NDArray, b: NDArray) -> float:
    return math.acos(min(1.0, max(-1.0, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])))


@njit(cache=True)
def ring(vertices: NDArray, middle: float, step: float) -> NDArray:
    """Longitude and latitude along the great-circle edges of a polygon inside one eighth of the sphere."""
    n = len(vertices)
    total = 0
    for k in range(n):
        total += int(_angle(vertices[k], vertices[(k + 1) % n]) / step) + 1
    lon = np.empty(total)
    lat = np.empty(total)
    pole = np.zeros(total, dtype=np.bool_)
    north = np.zeros(total, dtype=np.bool_)
    at = 0
    for k in range(n):
        a, b = vertices[k], vertices[(k + 1) % n]
        count = int(_angle(a, b) / step) + 1
        for i in range(count):
            t = i / count
            x = (1 - t) * a[0] + t * b[0]
            y = (1 - t) * a[1] + t * b[1]
            z = (1 - t) * a[2] + t * b[2]
            length = math.sqrt(x * x + y * y + z * z)
            x, y, z = x / length, y / length, z / length
            value = math.degrees(math.atan2(y, x))
            lon[at] = middle + (value - middle + 180.0) % 360.0 - 180.0
            lat[at] = math.degrees(math.asin(min(1.0, max(-1.0, z))))
            pole[at] = abs(z) > 1.0 - 1e-12
            north[at] = z > 0
            at += 1
    out = np.empty((2 * total, 2))
    size = 0
    for k in range(total):
        if pole[k]:  # a pole is a whole edge in longitude and latitude
            out[size, 0] = lon[k - 1]
            out[size + 1, 0] = lon[(k + 1) % total]
            out[size, 1] = out[size + 1, 1] = 90.0 if north[k] else -90.0
            size += 2
        else:
            out[size, 0], out[size, 1] = lon[k], lat[k]
            size += 1
    return out[:size]


@njit(cache=True)
def shared_edges(pieces: NDArray, counts: NDArray, unit: NDArray, step: float) -> tuple[NDArray, NDArray, NDArray]:
    """Points along the edges of a cell that lie on the boundary with a neighbor.

    Returns the points, and for each the row of *unit* of the neighbor and the length of edge it stands for.
    """
    capacity = 256
    points = np.empty((capacity, 3))
    neighbor = np.empty(capacity, dtype=np.int64)
    length = np.empty(capacity)
    size = 0
    for octant in range(8):
        n = counts[octant]
        if n < 3:
            continue
        for k in range(n):
            a, b = pieces[octant, k], pieces[octant, (k + 1) % n]
            which = -1
            for j in range(len(unit)):
                u = unit[j]
                if (
                    abs(a[0] * u[0] + a[1] * u[1] + a[2] * u[2]) < 1e-9
                    and abs(b[0] * u[0] + b[1] * u[1] + b[2] * u[2]) < 1e-9
                ):
                    which = j
                    break
            if which < 0:
                continue
            angle = _angle(a, b)
            count = int(angle / step) + 1
            if size + count > capacity:
                capacity = 2 * (size + count)
                grown = np.empty((capacity, 3))
                grown[:size] = points[:size]
                points = grown
                grown_neighbor = np.empty(capacity, dtype=np.int64)
                grown_neighbor[:size] = neighbor[:size]
                neighbor = grown_neighbor
                grown_length = np.empty(capacity)
                grown_length[:size] = length[:size]
                length = grown_length
            for i in range(count):
                t = (i + 0.5) / count
                x = (1 - t) * a[0] + t * b[0]
                y = (1 - t) * a[1] + t * b[1]
                z = (1 - t) * a[2] + t * b[2]
                norm = math.sqrt(x * x + y * y + z * z)
                points[size, 0], points[size, 1], points[size, 2] = x / norm, y / norm, z / norm
                neighbor[size] = which
                length[size] = angle / count
                size += 1
    return points[:size], neighbor[:size], length[:size]


@njit(cache=True)
def add_boundaries(
    jacobian: NDArray,
    i: int,
    near: NDArray,
    generators: NDArray,
    points: NDArray,
    neighbor: NDArray,
    length: NDArray,
    inside: NDArray,
) -> None:
    """Add the points of :func:`shared_edges` that are on the land to the derivative of the area of cell *i*."""
    own = generators[i]
    for p in range(len(points)):
        if not inside[p]:
            continue
        j = near[neighbor[p]]
        other = generators[j]
        m = points[p]
        ci = max(m[0] * own[0] + m[1] * own[1] + m[2] * own[2], 1e-3)
        cj = max(m[0] * other[0] + m[1] * other[1] + m[2] * other[2], 1e-3)
        square = 0.0
        for d in range(3):
            g = (own[d] - ci * m[d]) / ci - (other[d] - cj * m[d]) / cj
            square += g * g
        weight = length[p] / max(math.sqrt(square), 1e-9)
        jacobian[i, i] += weight
        jacobian[i, j] -= weight
