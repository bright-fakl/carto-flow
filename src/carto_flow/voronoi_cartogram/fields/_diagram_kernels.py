"""Compiled construction of power diagrams.

:func:`power_cells` builds the regular triangulation of the lifted generators by inserting one generator after the other
(Bowyer-Watson). The predicates are evaluated in floating point. Where the rounding error could decide the sign of one,
as for generators on one circle or closer than rounding can tell apart, the function reports failure and the caller
builds the diagram with Qhull.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

# Bound of the rounding error of a predicate, as a share of the sum of the magnitudes of its terms
ROUNDING = 1e-14
# Distance, in units of the size of the map, below which two corners are the same point
CORNER_TOL = 1e-11


@njit(cache=True)
def _conflict(x: NDArray, y: NDArray, w: NDArray, corners: NDArray, t: int, p: int) -> int:
    """1 if generator *p* has negative power to the power circle of triangle *t*, 0 if not, -1 if rounding decides."""
    a, b, c = corners[t, 0], corners[t, 1], corners[t, 2]
    ax, ay = x[a] - x[p], y[a] - y[p]
    bx, by = x[b] - x[p], y[b] - y[p]
    cx, cy = x[c] - x[p], y[c] - y[p]
    az = ax * ax + ay * ay - w[a] + w[p]
    bz = bx * bx + by * by - w[b] + w[p]
    cz = cx * cx + cy * cy - w[c] + w[p]
    det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    am = ax * ax + ay * ay + abs(w[a]) + abs(w[p])
    bm = bx * bx + by * by + abs(w[b]) + abs(w[p])
    cm = cx * cx + cy * cy + abs(w[c]) + abs(w[p])
    size = (
        abs(ax) * (abs(by) * cm + bm * abs(cy))
        + abs(ay) * (abs(bx) * cm + bm * abs(cx))
        + am * (abs(bx * cy) + abs(by * cx))
    )
    if abs(det) <= ROUNDING * size:
        return -1
    return 1 if det > 0.0 else 0


@njit(cache=True)
def _merge_corners(centers: NDArray, neighbor: NDArray, mark: NDArray, used: int) -> None:
    """Give the corners of neighboring triangles that coincide up to rounding one position.

    Four or more generators on one circle have one corner, which the triangles between them compute with different
    rounding. A side between two such copies would have an arbitrary direction, and clipping a ring along it could
    cut the whole cell away.
    """
    parent = np.arange(used)
    for t in range(used):
        if mark[t] < 0:
            continue
        for k in range(3):
            o = neighbor[t, k]
            if o < 0 or o > t:
                continue
            if abs(centers[t, 0] - centers[o, 0]) <= CORNER_TOL and abs(centers[t, 1] - centers[o, 1]) <= CORNER_TOL:
                a, b = t, o
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                while parent[b] != b:
                    parent[b] = parent[parent[b]]
                    b = parent[b]
                parent[max(a, b)] = min(a, b)
    for t in range(used):
        if mark[t] >= 0:
            root = t
            while parent[root] != root:
                root = parent[root]
            centers[t, 0], centers[t, 1] = centers[root, 0], centers[root, 1]


@njit(cache=True)
def power_cells(x: NDArray, y: NDArray, w: NDArray, order: NDArray) -> tuple[bool, NDArray, NDArray, NDArray, NDArray]:
    """The convex cells of a power diagram.

    Parameters
    ----------
    x, y, w : ndarray, shape (n + 4,)
        Positions and offsets of the generators. The last four are the corners, counterclockwise, of a square far
        outside the others; they bound the cells of the outer generators and have no cell in the result.
    order : ndarray of int, shape (n,)
        Order of insertion; generators that follow each other should be close together.

    Returns
    -------
    ok : bool
        ``False`` if the triangulation could not be built; the other arrays are then empty.
    vertices : ndarray, shape (m, 2)
        Corners of all cells, counterclockwise.
    start : ndarray, shape (n + 1,)
        The corners of cell *k* are ``vertices[start[k]:start[k + 1]]``; none for an empty cell.
    owner : ndarray, shape (m,)
        Cell of each corner.
    across : ndarray, shape (m,)
        Generator on the other side of the side that starts at each corner.
    """
    m = len(x)
    n = m - 4
    capacity = 2 * m + 8
    # corners of every triangle (counterclockwise), and the triangle across the side opposite each corner
    corners = np.empty((capacity, 3), np.int64)
    neighbor = np.empty((capacity, 3), np.int64)
    free = np.empty(capacity, np.int64)
    mark = np.zeros(capacity, np.int64)  # -1 for a free triangle, else the insertion whose cavity it was in
    corners[0, 0], corners[0, 1], corners[0, 2] = n, n + 1, n + 2
    corners[1, 0], corners[1, 1], corners[1, 2] = n, n + 2, n + 3
    neighbor[0, 0], neighbor[0, 1], neighbor[0, 2] = -1, 1, -1
    neighbor[1, 0], neighbor[1, 1], neighbor[1, 2] = -1, -1, 0
    used, released, last = 2, 0, 0
    cavity = np.empty(capacity, np.int64)
    side_from = np.empty(3 * capacity, np.int64)
    side_to = np.empty(3 * capacity, np.int64)
    side_outer = np.empty(3 * capacity, np.int64)
    new = np.empty(capacity, np.int64)
    starting_at = np.empty(m, np.int64)
    ending_at = np.empty(m, np.int64)
    none = np.empty(0, np.int64)
    failed = (False, np.empty((0, 2)), none, none, none)
    for insertion in range(len(order)):
        p = order[insertion]
        # walk from the last new triangle to the one that holds the generator
        t = last
        steps = 0
        moved = True
        while moved:
            moved = False
            for k in range(3):
                a, b = corners[t, (k + 1) % 3], corners[t, (k + 2) % 3]
                if neighbor[t, k] >= 0 and (x[b] - x[a]) * (y[p] - y[a]) < (y[b] - y[a]) * (x[p] - x[a]):
                    t = neighbor[t, k]
                    moved = True
                    break
            steps += 1
            if steps > capacity:
                return failed
        last = t
        conflict = _conflict(x, y, w, corners, t, p)
        if conflict < 0:
            return failed
        if conflict == 0:
            continue  # an empty cell
        # the triangles in conflict, and the sides around them
        stamp = insertion + 1
        mark[t] = stamp
        cavity[0] = t
        size, sides, head = 1, 0, 0
        while head < size:
            c = cavity[head]
            head += 1
            for k in range(3):
                outer = neighbor[c, k]
                if outer >= 0:
                    if mark[outer] == stamp:
                        continue
                    conflict = _conflict(x, y, w, corners, outer, p)
                    if conflict < 0:
                        return failed
                    if conflict:
                        mark[outer] = stamp
                        cavity[size] = outer
                        size += 1
                        continue
                side_from[sides] = corners[c, (k + 1) % 3]
                side_to[sides] = corners[c, (k + 2) % 3]
                side_outer[sides] = outer
                sides += 1
        for s in range(sides):
            u, v = side_from[s], side_to[s]
            left = (x[u] - x[p]) * (y[v] - y[p])
            right = (y[u] - y[p]) * (x[v] - x[p])
            if not left - right > ROUNDING * (abs(left) + abs(right)):
                return failed
        for i in range(size):
            mark[cavity[i]] = -1
            free[released] = cavity[i]
            released += 1
        # one new triangle from the generator to every side
        for s in range(sides):
            if released:
                released -= 1
                triangle = free[released]
            elif used < capacity:
                triangle = used
                used += 1
            else:
                return failed
            mark[triangle] = 0
            new[s] = triangle
            starting_at[side_from[s]] = triangle
            ending_at[side_to[s]] = triangle
        for s in range(sides):
            triangle, u, v, outer = new[s], side_from[s], side_to[s], side_outer[s]
            corners[triangle, 0], corners[triangle, 1], corners[triangle, 2] = p, u, v
            neighbor[triangle, 0] = outer
            neighbor[triangle, 1] = starting_at[v]
            neighbor[triangle, 2] = ending_at[u]
            if outer >= 0:
                for k in range(3):
                    if corners[outer, k] != u and corners[outer, k] != v:
                        neighbor[outer, k] = triangle
        last = new[0]

    # the corner of the cells at every triangle, and one triangle of every generator
    centers = np.empty((used, 2))
    triangle_of = np.full(m, -1)
    for t in range(used):
        if mark[t] < 0:
            continue
        a, b, c = corners[t, 0], corners[t, 1], corners[t, 2]
        bx, by = x[b] - x[a], y[b] - y[a]
        cx, cy = x[c] - x[a], y[c] - y[a]
        det = bx * cy - by * cx
        if not det > 0.0:
            return failed
        rb = 0.5 * (bx * bx + by * by - w[b] + w[a])
        rc = 0.5 * (cx * cx + cy * cy - w[c] + w[a])
        centers[t, 0] = x[a] + (rb * cy - rc * by) / det
        centers[t, 1] = y[a] + (bx * rc - cx * rb) / det
        triangle_of[a] = triangle_of[b] = triangle_of[c] = t
    _merge_corners(centers, neighbor, mark, used)
    start = np.zeros(n + 1, np.int64)
    vertices = np.empty((3 * used, 2))
    owner = np.empty(3 * used, np.int64)
    across = np.empty(3 * used, np.int64)
    found = 0
    for i in range(n):
        first = triangle_of[i]
        if first >= 0:
            # the triangles around the generator, counterclockwise
            t = first
            while True:
                k = 0 if corners[t, 0] == i else (1 if corners[t, 1] == i else 2)
                if found >= len(owner):
                    return failed
                vertices[found, 0], vertices[found, 1] = centers[t, 0], centers[t, 1]
                owner[found] = i
                across[found] = corners[t, (k + 2) % 3]
                found += 1
                t = neighbor[t, (k + 1) % 3]
                if t == first:
                    break
                if t < 0:
                    return failed
        start[i + 1] = found
    return True, vertices[:found].copy(), start, owner[:found].copy(), across[:found].copy()


@njit(cache=True, parallel=True)
def lowest_powers(vertices: NDArray, powers: NDArray, points: NDArray) -> NDArray:
    """For every point the smallest ``|v - point|^2 - power(v)`` over the *vertices*."""
    out = np.empty(len(points))
    for k in prange(len(points)):
        px, py = points[k, 0], points[k, 1]
        lowest = np.inf
        for v in range(len(vertices)):
            value = (vertices[v, 0] - px) ** 2 + (vertices[v, 1] - py) ** 2 - powers[v]
            lowest = min(lowest, value)
        out[k] = lowest
    return out


@njit(cache=True)
def insertion_order(points: NDArray) -> NDArray:
    """The points along columns that are passed alternately upward and downward."""
    n = len(points)
    columns = max(1, int(np.sqrt(n / 4.0)))
    xmin, xmax = points[:, 0].min(), points[:, 0].max()
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    key = np.empty(n)
    for i in range(n):
        column = min(columns - 1, int((points[i, 0] - xmin) / max(xmax - xmin, 1e-300) * columns))
        up = (points[i, 1] - ymin) / max(ymax - ymin, 1e-300)
        key[i] = column + 0.999 * (up if column % 2 == 0 else 1.0 - up)
    return np.argsort(key, kind="mergesort")
