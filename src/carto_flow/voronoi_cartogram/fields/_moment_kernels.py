"""Compiled geometry of power diagrams clipped to the land.

Each ring of the land is clipped to a convex cell by the cell's sides one after the other (Sutherland-Hodgman). For a
ring that is not convex, the result can have edges that run back and forth along a side of the cell. They cancel in the
integrals and in the signed length along the side, which are therefore exact.

A cell far from every ring needs no clipping: it is measured as it is. A grid over the land tells which cells these are
(:func:`outside_counts`).
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(cache=True)
def walk_cells(order_start: NDArray, following: NDArray) -> NDArray:
    """The corners of every cell in the order in which its outline visits them.

    The corners of cell *k* are numbered ``order_start[k]:order_start[k + 1]`` and ``following[c]`` is the corner after
    corner ``c`` on the outline.
    """
    order = np.empty(len(following), np.int64)
    for k in range(len(order_start) - 1):
        corner = order_start[k]
        for place in range(order_start[k], order_start[k + 1]):
            order[place] = corner
            corner = following[corner]
    return order


@njit(cache=True)
def _widen(
    land: NDArray, land_cell: NDArray, at_corner: NDArray, found: int, size: int
) -> tuple[NDArray, NDArray, NDArray]:
    """The arrays of the vertices on land with room for *size* more."""
    wider = np.empty((2 * (found + size), 2))
    owners = np.empty(len(wider), np.int64)
    corners = np.empty(len(wider), np.bool_)
    wider[:found] = land[:found]
    owners[:found] = land_cell[:found]
    corners[:found] = at_corner[:found]
    return wider, owners, corners


@njit(cache=True)
def outside_counts(outside: NDArray) -> NDArray:
    """Summed-area table: ``out[a, b]`` is the number of ``True`` in ``outside[:a, :b]``."""
    out = np.zeros((outside.shape[0] + 1, outside.shape[1] + 1), np.int64)
    for a in range(outside.shape[0]):
        for b in range(outside.shape[1]):
            out[a + 1, b + 1] = out[a, b + 1] + out[a + 1, b] - out[a, b] + outside[a, b]
    return out


@njit(cache=True)
def measure_cells(
    vertices: NDArray,
    cell_start: NDArray,
    centers: NDArray,
    rings: NDArray,
    ring_start: NDArray,
    ring_box: NDArray,
    which: NDArray,
    collect: bool,
    grid: NDArray,
    counts: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Area, first moments and side lengths of the part of every convex cell that lies on land.

    Parameters
    ----------
    vertices, cell_start : ndarray
        Vertices of the cells, counterclockwise and not repeated; those of cell *k* are
        ``vertices[cell_start[k]:cell_start[k + 1]]``. Side ``s`` runs from vertex ``s`` to the next of its cell.
    centers : ndarray, shape (n, 2)
        The point ``c`` of each cell.
    rings, ring_start, ring_box : ndarray
        Vertices of the land rings, not repeated (shells counterclockwise, holes clockwise), the start of each ring and
        its bounds ``(xmin, ymin, xmax, ymax)``.
    which : ndarray of bool, shape (n,)
        Cells to measure.
    collect : bool
        Also return the vertices of the parts on land.
    grid : ndarray, shape (4,)
        Lower left corner and number of grid cells per unit length in x and y of the grid of *counts*.
    counts : ndarray
        :func:`outside_counts` of the grid cells that are not entirely on land.

    Returns
    -------
    moments : ndarray, shape (3, n)
        Area and the integrals of ``x - c`` and ``y - c``.
    side_length : ndarray, shape (len(vertices),)
        Length on land of every side.
    land : ndarray, shape (m, 2)
        Vertices of the parts of the cells on land, if *collect*.
    land_cell : ndarray, shape (m,)
        The cell of each.
    at_corner : ndarray of bool, shape (m,)
        Vertices where two sides of their cell meet. Only these can lie off the land.
    """
    n = len(cell_start) - 1
    moments = np.zeros((3, n))
    side_length = np.zeros(len(vertices))
    land = np.empty((1024 if collect else 1, 2))
    land_cell = np.empty(len(land), np.int64)
    at_corner = np.empty(len(land), np.bool_)
    found = 0
    longest = 0
    for r in range(len(ring_start) - 1):
        longest = max(longest, ring_start[r + 1] - ring_start[r])
    capacity = 4 * longest + 64
    subject = np.empty((capacity, 2))
    clipped = np.empty((capacity, 2))
    along = np.empty(capacity, np.int64)  # side on which the edge from a vertex to the next lies, -1 on a ring
    clipped_along = np.empty(capacity, np.int64)
    for k in range(n):
        first, last = cell_start[k], cell_start[k + 1]
        if last - first < 3 or not which[k]:
            continue
        cx, cy = centers[k, 0], centers[k, 1]
        xmin = xmax = vertices[first, 0]
        ymin = ymax = vertices[first, 1]
        for v in range(first + 1, last):
            xmin = min(xmin, vertices[v, 0])
            xmax = max(xmax, vertices[v, 0])
            ymin = min(ymin, vertices[v, 1])
            ymax = max(ymax, vertices[v, 1])
        # grid cells that the bounding box of the cell touches
        a0 = int(np.floor((xmin - grid[0]) * grid[2]))
        a1 = int(np.floor((xmax - grid[0]) * grid[2]))
        b0 = int(np.floor((ymin - grid[1]) * grid[3]))
        b1 = int(np.floor((ymax - grid[1]) * grid[3]))
        on_grid = a0 >= 0 and b0 >= 0 and a1 < counts.shape[0] - 1 and b1 < counts.shape[1] - 1
        if on_grid and counts[a1 + 1, b1 + 1] - counts[a0, b1 + 1] - counts[a1 + 1, b0] + counts[a0, b0] == 0:
            if collect:
                size = last - first
                if found + size > len(land):
                    land, land_cell, at_corner = _widen(land, land_cell, at_corner, found, size)
                land[found : found + size] = vertices[first:last]
                land_cell[found : found + size] = k
                at_corner[found : found + size] = False
                found += size
            x0, y0 = vertices[last - 1, 0] - cx, vertices[last - 1, 1] - cy
            previous = last - 1
            for v in range(first, last):
                x1, y1 = vertices[v, 0] - cx, vertices[v, 1] - cy
                cross = x0 * y1 - x1 * y0
                moments[0, k] += cross / 2.0
                moments[1, k] += cross * (x0 + x1) / 6.0
                moments[2, k] += cross * (y0 + y1) / 6.0
                side_length[previous] = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
                x0, y0, previous = x1, y1, v
            continue
        for r in range(len(ring_start) - 1):
            if ring_box[r, 0] > xmax or ring_box[r, 2] < xmin or ring_box[r, 1] > ymax or ring_box[r, 3] < ymin:
                continue
            size = ring_start[r + 1] - ring_start[r]
            for v in range(size):
                subject[v, 0] = rings[ring_start[r] + v, 0] - cx
                subject[v, 1] = rings[ring_start[r] + v, 1] - cy
                along[v] = -1
            for side in range(first, last):
                if size == 0:
                    break
                after = side + 1 if side + 1 < last else first
                ax, ay = vertices[side, 0] - cx, vertices[side, 1] - cy
                dx, dy = vertices[after, 0] - cx - ax, vertices[after, 1] - cy - ay
                if 2 * size > capacity:
                    capacity = 4 * size
                    wider = np.empty((capacity, 2))
                    wider_along = np.empty(capacity, np.int64)
                    wider[:size] = subject[:size]
                    wider_along[:size] = along[:size]
                    subject, along = wider, wider_along
                    clipped = np.empty((capacity, 2))
                    clipped_along = np.empty(capacity, np.int64)
                kept = 0
                x0, y0, side_of_0 = subject[size - 1, 0], subject[size - 1, 1], along[size - 1]
                inner0 = dx * (y0 - ay) - dy * (x0 - ax)  # positive on the inner side
                for v in range(size):
                    x1, y1, side_of_1 = subject[v, 0], subject[v, 1], along[v]
                    inner1 = dx * (y1 - ay) - dy * (x1 - ax)
                    if (inner0 >= 0.0) != (inner1 >= 0.0):
                        t = inner0 / (inner0 - inner1)
                        clipped[kept, 0] = x0 + t * (x1 - x0)
                        clipped[kept, 1] = y0 + t * (y1 - y0)
                        # leaving the half-plane the outline goes on along this side, entering it along the old edge
                        clipped_along[kept] = side if inner0 >= 0.0 else side_of_0
                        kept += 1
                    if inner1 >= 0.0:
                        clipped[kept, 0] = x1
                        clipped[kept, 1] = y1
                        clipped_along[kept] = side_of_1
                        kept += 1
                    x0, y0, side_of_0, inner0 = x1, y1, side_of_1, inner1
                subject, clipped = clipped, subject
                along, clipped_along = clipped_along, along
                size = kept
            if size == 0:
                continue
            if collect:
                if found + size > len(land):
                    land, land_cell, at_corner = _widen(land, land_cell, at_corner, found, size)
                previous = along[size - 1]
                for v in range(size):
                    land[found, 0] = subject[v, 0] + cx
                    land[found, 1] = subject[v, 1] + cy
                    land_cell[found] = k
                    at_corner[found] = previous >= 0 and along[v] >= 0 and previous != along[v]
                    previous = along[v]
                    found += 1
            x0, y0, side_of_0 = subject[size - 1, 0], subject[size - 1, 1], along[size - 1]
            for v in range(size):
                x1, y1 = subject[v, 0], subject[v, 1]
                cross = x0 * y1 - x1 * y0
                moments[0, k] += cross / 2.0
                moments[1, k] += cross * (x0 + x1) / 6.0
                moments[2, k] += cross * (y0 + y1) / 6.0
                if side_of_0 >= 0:
                    after = side_of_0 + 1 if side_of_0 + 1 < last else first
                    dx = vertices[after, 0] - vertices[side_of_0, 0]
                    dy = vertices[after, 1] - vertices[side_of_0, 1]
                    norm = np.sqrt(dx * dx + dy * dy)
                    if norm > 0.0:
                        side_length[side_of_0] += ((x1 - x0) * dx + (y1 - y0) * dy) / norm
                x0, y0, side_of_0 = x1, y1, along[v]
    return moments, side_length, land[:found], land_cell[:found], at_corner[:found]


@njit(cache=True)
def nearest_on_segments(points: NDArray, starts: NDArray, ends: NDArray) -> tuple[NDArray, NDArray]:
    """Nearest point on the segments ``starts[i]-ends[i]`` to every point, and the index of its segment."""
    nearest = np.empty((len(points), 2))
    segment = np.empty(len(points), np.int64)
    for k in range(len(points)):
        px, py = points[k, 0], points[k, 1]
        best = np.inf
        for i in range(len(starts)):
            dx, dy = ends[i, 0] - starts[i, 0], ends[i, 1] - starts[i, 1]
            length = dx * dx + dy * dy
            t = 0.0
            if length > 0.0:
                t = min(1.0, max(0.0, ((px - starts[i, 0]) * dx + (py - starts[i, 1]) * dy) / length))
            x, y = starts[i, 0] + t * dx, starts[i, 1] + t * dy
            distance = (px - x) ** 2 + (py - y) ** 2
            if distance < best:
                best = distance
                nearest[k, 0], nearest[k, 1], segment[k] = x, y, i
    return nearest, segment
