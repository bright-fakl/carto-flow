"""Area and first moments of the parts of convex cells that lie on land.

Each ring of the land is clipped to the cell by the cell's edges one after the other (Sutherland-Hodgman). For a ring
that is not convex, the result can have edges that run back and forth along a side of the cell; they cancel in the
integrals, which are therefore exact.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(cache=True)
def _add_moments(out: NDArray, k: int, ring: NDArray) -> None:
    """Add the area and the first moments of *ring* to column *k* of *out*."""
    x0, y0 = ring[len(ring) - 1, 0], ring[len(ring) - 1, 1]
    for v in range(len(ring)):
        x1, y1 = ring[v, 0], ring[v, 1]
        cross = x0 * y1 - x1 * y0
        out[0, k] += cross / 2.0
        out[1, k] += cross * (x0 + x1) / 6.0
        out[2, k] += cross * (y0 + y1) / 6.0
        x0, y0 = x1, y1


@njit(cache=True)
def clipped_moments(
    cells: NDArray,
    cell_start: NDArray,
    centers: NDArray,
    inside: NDArray,
    cell_ptr: NDArray,
    rings: NDArray,
    ring_start: NDArray,
    pair_ring: NDArray,
) -> NDArray:
    """Area and the integrals of ``x - c`` and ``y - c`` over the land of each cell, shape (3, n).

    Parameters
    ----------
    cells, cell_start : ndarray
        Vertices of the convex cells, counterclockwise and not repeated; those of cell *k* are
        ``cells[cell_start[k]:cell_start[k + 1]]``.
    centers : ndarray, shape (n, 2)
        The point ``c`` of each cell.
    inside : ndarray of bool, shape (n,)
        Cells that are land everywhere; they are integrated as they are.
    cell_ptr, pair_ring : ndarray
        The land rings that can reach into cell *k* are ``pair_ring[cell_ptr[k]:cell_ptr[k + 1]]``.
    rings, ring_start : ndarray
        Vertices of the land rings, not repeated; shells counterclockwise, holes clockwise.
    """
    n = len(centers)
    out = np.zeros((3, n))
    longest = 0
    for r in range(len(ring_start) - 1):
        longest = max(longest, ring_start[r + 1] - ring_start[r])
    subject = np.empty((2 * longest + 16, 2))
    clipped = np.empty((2 * longest + 16, 2))
    for k in range(n):
        first, last = cell_start[k], cell_start[k + 1]
        cx, cy = centers[k, 0], centers[k, 1]
        if inside[k]:
            _add_moments(out, k, cells[first:last] - centers[k])
            continue
        for p in range(cell_ptr[k], cell_ptr[k + 1]):
            r = pair_ring[p]
            size = ring_start[r + 1] - ring_start[r]
            for v in range(size):
                subject[v, 0] = rings[ring_start[r] + v, 0] - cx
                subject[v, 1] = rings[ring_start[r] + v, 1] - cy
            for e in range(first, last):
                if size == 0:
                    break
                after = e + 1 if e + 1 < last else first
                ax, ay = cells[e, 0] - cx, cells[e, 1] - cy
                dx, dy = cells[after, 0] - cx - ax, cells[after, 1] - cy - ay
                if len(clipped) < 2 * size:
                    clipped = np.empty((4 * size, 2))
                    grown = np.empty((4 * size, 2))
                    grown[:size] = subject[:size]
                    subject = grown
                kept = 0
                x0, y0 = subject[size - 1, 0], subject[size - 1, 1]
                side0 = dx * (y0 - ay) - dy * (x0 - ax)  # positive on the inner side
                for v in range(size):
                    x1, y1 = subject[v, 0], subject[v, 1]
                    side1 = dx * (y1 - ay) - dy * (x1 - ax)
                    if (side0 >= 0.0) != (side1 >= 0.0):
                        t = side0 / (side0 - side1)
                        clipped[kept, 0] = x0 + t * (x1 - x0)
                        clipped[kept, 1] = y0 + t * (y1 - y0)
                        kept += 1
                    if side1 >= 0.0:
                        clipped[kept, 0] = x1
                        clipped[kept, 1] = y1
                        kept += 1
                    x0, y0, side0 = x1, y1, side1
                subject, clipped = clipped, subject
                size = kept
            if size:
                _add_moments(out, k, subject[:size])
    return out
