"""
Compiled loops of the component scaling: distances from grid cells to coasts, and the sums of the fit.

The distances are a transform over the grid. The cells next to every edge take that edge; four sweeps then pass the
nearest edge on from cell to cell, and every cell holds the exact distance to the edge it has. A cell can miss the
nearest edge where several pass close by; the error is then a small fraction of a cell.

Functions
---------
plane_distances
    Distance from the cells of a window of a plane grid to the nearest of a set of edges.
sphere_distances
    The same for rows of the longitude-latitude grid of the sphere.
plane_pair
    The sums of the fit over the facing points of two components in the plane.
sphere_pair
    The same on the sphere.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

__all__ = ["plane_distances", "plane_pair", "sphere_distances", "sphere_pair"]


@njit(cache=True)
def _plane_square(px: float, py: float, a: NDArray, b: NDArray, s: int) -> float:
    """Squared distance from a point to edge *s*."""
    ex, ey = b[s, 0] - a[s, 0], b[s, 1] - a[s, 1]
    e2 = ex * ex + ey * ey
    t = min(max(((px - a[s, 0]) * ex + (py - a[s, 1]) * ey) / e2, 0.0), 1.0) if e2 > 0 else 0.0
    return (px - a[s, 0] - t * ex) ** 2 + (py - a[s, 1] - t * ey) ** 2


@njit(cache=True)
def plane_distances(a: NDArray, b: NDArray, x: NDArray, y: NDArray, reach: float) -> NDArray:
    """Distance from the cell centers ``(x, y)`` to the nearest edge from *a* to *b*, ``inf`` from *reach* on."""
    nx, ny = len(x), len(y)
    dx = x[1] - x[0] if nx > 1 else 1.0
    dy = y[1] - y[0] if ny > 1 else 1.0
    squared = np.full((ny, nx), np.inf)
    edge = np.full((ny, nx), -1)
    for s in range(len(a)):  # the cells along the edge and their neighbors, beyond the window those on its border
        steps = int(max(abs(b[s, 0] - a[s, 0]) / dx, abs(b[s, 1] - a[s, 1]) / dy)) + 1
        last_i, last_j = -9, -9
        for k in range(steps + 1):
            t = k / steps
            i = min(max(round((a[s, 0] + t * (b[s, 0] - a[s, 0]) - x[0]) / dx), 0), nx - 1)
            j = min(max(round((a[s, 1] + t * (b[s, 1] - a[s, 1]) - y[0]) / dy), 0), ny - 1)
            if i == last_i and j == last_j:
                continue
            last_i, last_j = i, j
            for jj in range(max(j - 1, 0), min(j + 2, ny)):
                for ii in range(max(i - 1, 0), min(i + 2, nx)):
                    value = _plane_square(x[ii], y[jj], a, b, s)
                    if value < squared[jj, ii]:
                        squared[jj, ii] = value
                        edge[jj, ii] = s
    for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        for j in range(0 if sy > 0 else ny - 1, ny if sy > 0 else -1, sy):
            for i in range(0 if sx > 0 else nx - 1, nx if sx > 0 else -1, sx):
                for jj, ii in ((j - sy, i), (j, i - sx), (j - sy, i - sx)):
                    if 0 <= jj < ny and 0 <= ii < nx:
                        s = edge[jj, ii]
                        if s >= 0 and s != edge[j, i]:
                            value = _plane_square(x[i], y[j], a, b, s)
                            if value < squared[j, i]:
                                squared[j, i] = value
                                edge[j, i] = s
    distance = np.sqrt(squared)
    for j in range(ny):
        for i in range(nx):
            if distance[j, i] >= reach:
                distance[j, i] = np.inf
    return distance


@njit(cache=True)
def _sphere_square(node: NDArray, a: NDArray, b: NDArray, s: int) -> float:
    """Squared chord from a point of the unit sphere to the great circle arc *s*."""
    ex, ey, ez = b[s, 0] - a[s, 0], b[s, 1] - a[s, 1], b[s, 2] - a[s, 2]
    e2 = ex * ex + ey * ey + ez * ez
    px, py, pz = node[0] - a[s, 0], node[1] - a[s, 1], node[2] - a[s, 2]
    t = min(max((px * ex + py * ey + pz * ez) / e2, 0.0), 1.0) if e2 > 0 else 0.0
    qx, qy, qz = a[s, 0] + t * ex, a[s, 1] + t * ey, a[s, 2] + t * ez
    norm = np.sqrt(qx * qx + qy * qy + qz * qz)  # the point of the chord, put on the sphere
    return (node[0] - qx / norm) ** 2 + (node[1] - qy / norm) ** 2 + (node[2] - qz / norm) ** 2


@njit(cache=True)
def sphere_distances(
    a: NDArray,
    b: NDArray,
    nodes: NDArray,
    nx: int,
    ny: int,
    j0: int,
    j1: int,
    first: int,
    count: int,
    reach: float,
    wrap: int,
) -> NDArray:
    """Distance, as an angle, from the cells of a window of the grid to the nearest of the great circle arcs from *a* to
    *b* (unit vectors), ``inf`` from the angle *reach* on. The window is the rows ``j0:j1`` and *count* columns from
    *first*, around longitude 180 if it goes past it. *nodes* are the cell centers, row by row. A window of all columns
    closes on itself: the sweeps go *wrap* cells past its end, and next to a pole a cell also takes from the opposite
    meridian.
    """
    rows = j1 - j0
    whole = count == nx
    squared = np.full((rows, count), np.inf)
    edge = np.full((rows, count), -1)
    dlon, dlat = 2.0 * np.pi / nx, np.pi / ny
    for s in range(len(a)):
        chord = np.sqrt((b[s, 0] - a[s, 0]) ** 2 + (b[s, 1] - a[s, 1]) ** 2 + (b[s, 2] - a[s, 2]) ** 2)
        steps = int(chord / dlat) + 1
        last_i, last_j = -9, -9
        for k in range(steps + 1):
            t = k / steps
            px = a[s, 0] + t * (b[s, 0] - a[s, 0])
            py = a[s, 1] + t * (b[s, 1] - a[s, 1])
            pz = a[s, 2] + t * (b[s, 2] - a[s, 2])
            lat = np.arctan2(pz, np.hypot(px, py))
            i = (int((np.arctan2(py, px) + np.pi) / dlon) - first) % nx
            if i >= count:  # just outside the window: its nearer border
                i = count - 1 if i - count < nx - i else 0
            j = min(max(int((lat + 0.5 * np.pi) / dlat) - j0, 0), rows - 1)
            if i == last_i and j == last_j:
                continue
            last_i, last_j = i, j
            for jj in range(max(j - 1, 0), min(j + 2, rows)):
                for step in (-1, 0, 1):
                    ii = i + step
                    if whole:
                        ii %= nx
                    elif not 0 <= ii < count:
                        continue
                    value = _sphere_square(nodes[(j0 + jj) * nx + (first + ii) % nx], a, b, s)
                    if value < squared[jj, ii]:
                        squared[jj, ii] = value
                        edge[jj, ii] = s
    for sy, sx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        for j in range(0 if sy > 0 else rows - 1, rows if sy > 0 else -1, sy):
            at_pole = (j0 + j == 0) or (j0 + j == ny - 1)
            for k in range(count + (wrap if whole else 0)):
                i = k % count if sx > 0 else (count - 1 - k) % count
                before = i - sx
                if whole:
                    before %= nx
                for n in range(4):
                    if n == 0:
                        jj, ii = j - sy, i
                    elif n == 1:
                        jj, ii = j, before
                    elif n == 2:
                        jj, ii = j - sy, before
                    elif at_pole and whole:
                        jj, ii = j, (i + nx // 2) % nx
                    else:
                        continue
                    if 0 <= jj < rows and 0 <= ii < count:
                        s = edge[jj, ii]
                        if s >= 0 and s != edge[j, i]:
                            value = _sphere_square(nodes[(j0 + j) * nx + (first + i) % nx], a, b, s)
                            if value < squared[j, i]:
                                squared[j, i] = value
                                edge[j, i] = s
    distance = np.empty((rows, count))
    for j in range(rows):
        for i in range(count):
            angle = 2.0 * np.arcsin(min(np.sqrt(squared[j, i]) / 2.0, 1.0)) if edge[j, i] >= 0 else np.inf
            distance[j, i] = angle if angle < reach else np.inf
    return distance


@njit(cache=True)
def plane_pair(
    q: NDArray,
    p: NDArray,
    gap: NDArray,
    center_a: NDArray,
    center_b: NDArray,
    rate_a: float,
    rate_b: float,
    rate: float,
    reach: float,
    width: float,
) -> tuple[float, float, float]:
    """The sum of the weights ``exp(-(gap / reach)**2) / (gap + width)**2`` over facing points *q* and *p* of two
    components, and the weighted sum of the misfit ``v_b(p) - v_a(q) - rate (p - q)`` of their scalings.
    """
    total = x = y = 0.0
    for n in range(len(q)):
        weight = np.exp(-((gap[n] / reach) ** 2)) / (gap[n] + width) ** 2
        total += weight
        x += weight * (rate_b * (p[n, 0] - center_b[0]) - rate_a * (q[n, 0] - center_a[0]) - rate * (p[n, 0] - q[n, 0]))
        y += weight * (rate_b * (p[n, 1] - center_b[1]) - rate_a * (q[n, 1] - center_a[1]) - rate * (p[n, 1] - q[n, 1]))
    return total, x, y


@njit(cache=True)
def sphere_pair(
    q: NDArray,
    p: NDArray,
    gap: NDArray,
    center_a: NDArray,
    center_b: NDArray,
    rate_a: float,
    rate_b: float,
    rate: float,
    reach: float,
    width: float,
    radius: float,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """As :func:`plane_pair` for unit vectors, with the scaling ``radius rate ((x . center) x - center)``.

    Returns the weighted sums of ``q x misfit`` and ``p x misfit``, and for ``(u, v)`` = ``(q, q)``, ``(p, p)`` and
    ``(q, p)`` the sum of ``weight ((u . v) I - v u')``.
    """
    cross_q, cross_p = np.zeros(3), np.zeros(3)
    qq, pp, qp = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    misfit = np.zeros(3)
    for n in range(len(q)):
        weight = np.exp(-((gap[n] / reach) ** 2)) / (gap[n] + width) ** 2
        cos_a = q[n, 0] * center_a[0] + q[n, 1] * center_a[1] + q[n, 2] * center_a[2]
        cos_b = p[n, 0] * center_b[0] + p[n, 1] * center_b[1] + p[n, 2] * center_b[2]
        for i in range(3):
            misfit[i] = radius * (
                rate_b * (cos_b * p[n, i] - center_b[i])
                - rate_a * (cos_a * q[n, i] - center_a[i])
                - rate * (p[n, i] - q[n, i])
            )
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            cross_q[i] += weight * (q[n, j] * misfit[k] - q[n, k] * misfit[j])
            cross_p[i] += weight * (p[n, j] * misfit[k] - p[n, k] * misfit[j])
            for m in range(3):
                qq[i, m] -= weight * q[n, i] * q[n, m]
                pp[i, m] -= weight * p[n, i] * p[n, m]
                qp[i, m] -= weight * p[n, i] * q[n, m]
        square_q = weight * (q[n, 0] ** 2 + q[n, 1] ** 2 + q[n, 2] ** 2)
        square_p = weight * (p[n, 0] ** 2 + p[n, 1] ** 2 + p[n, 2] ** 2)
        product = weight * (q[n, 0] * p[n, 0] + q[n, 1] * p[n, 1] + q[n, 2] * p[n, 2])
        for i in range(3):
            qq[i, i] += square_q
            pp[i, i] += square_p
            qp[i, i] += product
    return cross_q, cross_p, qq, pp, qp
