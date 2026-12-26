"""Points on edges whose straight segments cross where the edges do not.

A computation draws straight segments between the points of an edge, while the input means another line: the shortest
path for longitude and latitude, the straight line of its own coordinates for a projected input. Where two segments of
different edges cross and the two edges do not meet in the input, both edges are cut into more pieces on the line that
is meant, until no such crossing is left. Edges of different regions whose meant lines cross get no points, since the
regions overlap however many they get, and are reported. The map on the sphere and the conversion to a flat projection share this.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from numpy.typing import NDArray

from . import plane

__all__ = ["REFINEMENTS", "untangle"]

#: Doublings of the pieces of an edge that crosses another one, at most: from 25 km to 25 m, from 1 degree to 100 m.
REFINEMENTS = 10
# unit vectors this close to a pole are on it
_ON_POLE = 1e-12


def untangle(
    pieces: NDArray,
    inner: Callable[[NDArray, NDArray], tuple[NDArray, NDArray]],
    begin: NDArray,
    end: NDArray,
    given: NDArray,
    geographic: bool,
    tolerance: float,
    drawn: NDArray | None = None,
    paths_cross: Callable[[NDArray], NDArray] | None = None,
) -> tuple[NDArray, NDArray]:
    """The number of pieces of every edge at which the segments of two edges cross only where the edges meet as given.

    All edges are tested against all others, of whatever region they are.

    Parameters
    ----------
    pieces : numpy.ndarray
        Pieces of every edge at the start.
    inner : callable
        ``inner(edges, pieces)`` gives the drawn positions of the points that cut *edges* into *pieces*, and where the
        points of every edge start among them.
    begin, end : numpy.ndarray
        Drawn positions of the ends of the edges, unit vectors on the sphere (drawn by longitude and the sine of the
        latitude) or points of the plane.
    given : numpy.ndarray
        ``(n, 2, 2)`` ends of the edges in the coordinates of the input, where an edge is a straight line. Two edges
        that cross or touch there, other than at a shared end, may cross as drawn.
    geographic : bool
        *given* is in longitude and latitude, and every edge goes the short way around.
    tolerance : float
        Distance in the units of *given* up to which edges touch.
    drawn : numpy.ndarray, optional
        Mask of the edges that are drawn as connected lines; others take no part.
    paths_cross : callable, optional
        ``paths_cross(pairs)`` marks the ``(k, 2)`` pairs of edges that get no points: edges of different regions
        whose meant lines cross, so that the regions overlap however many points they get.

    Returns
    -------
    pieces : numpy.ndarray
        Pieces of every edge. Edges that still cross after :data:`REFINEMENTS` doublings keep those given.
    unresolved : numpy.ndarray
        ``(k, 2)`` pairs of edges that still cross, or whose meant lines cross.
    """
    n = len(pieces)
    start_pieces = pieces
    drawn = np.ones(n, dtype=bool) if drawn is None else drawn
    between: list[NDArray] = [np.empty((0, begin.shape[1]))] * n
    changed: NDArray = np.arange(n)
    exempt: dict[tuple[int, int], bool] = {}
    hopeless: dict[tuple[int, int], bool] = {}
    for refinement in range(REFINEMENTS + 1):
        start, position = inner(changed, pieces[changed])
        for k, e in enumerate(changed.tolist()):
            between[e] = position[start[k] : start[k + 1]]
        first = np.concatenate([[0], np.cumsum(pieces)])
        of_edge = np.repeat(np.arange(n), pieces)
        # a map without borders has no edges at all
        cuts = np.concatenate([np.empty((0, begin.shape[1])), *between])
        u, v = np.empty((first[-1], begin.shape[1])), np.empty((first[-1], begin.shape[1]))
        u[first[:-1]], v[first[1:] - 1] = begin, end
        interior = np.ones(first[-1], dtype=bool)
        interior[first[:-1]] = False
        u[interior] = cuts
        interior = np.ones(first[-1], dtype=bool)
        interior[first[1:] - 1] = False
        v[interior] = cuts

        segments = np.flatnonzero(drawn[of_edge])
        pairs = np.sort(of_edge[segments[_crossing_segments(u[segments], v[segments])]], axis=1)
        pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
        new = [pair for pair in map(tuple, pairs.tolist()) if pair not in exempt]
        if new:
            met = _meet(given[[i for i, _ in new]], given[[j for _, j in new]], geographic, tolerance)
            exempt.update(zip(new, met.tolist(), strict=True))
            crossed = np.zeros(len(new), dtype=bool) if paths_cross is None else paths_cross(np.array(new))
            hopeless.update(zip(new, (crossed & ~met).tolist(), strict=True))
        found = [p for p in map(tuple, pairs.tolist()) if not exempt[p]]
        pairs = np.array([p for p in found if not hopeless[p]], dtype=np.int64).reshape(-1, 2)
        if not len(pairs):
            break
        changed = np.unique(pairs)
        if refinement < REFINEMENTS:
            pieces = pieces.copy()
            pieces[changed] *= 2
    if len(pairs):  # the refinement did not end: these edges stay as they were
        pieces = pieces.copy()
        pieces[changed] = start_pieces[changed]
    never = [p for p, value in hopeless.items() if value]
    return pieces, np.concatenate([pairs, np.array(never, dtype=np.int64).reshape(-1, 2)])


def _meet(one: NDArray, other: NDArray, geographic: bool, tolerance: float) -> NDArray:
    """Whether the edges of two stacks ``(k, 2, 2)`` of straight lines cross or touch other than at a shared end."""
    one, other = one.copy(), other.copy()
    shifts: tuple[float, ...] = (0.0,)
    if geographic:
        for lines in (one, other):
            lines[:, 1, 0] += 360.0 * np.round((lines[:, 0, 0] - lines[:, 1, 0]) / 360.0)
        other[:, :, 0] += 360.0 * np.round((one[:, 0, 0] - other[:, 0, 0]) / 360.0)[:, None]
        # the two sides of longitude 180 are one place
        shifts = (-360.0, 0.0, 360.0)
    met = np.zeros(len(one), dtype=bool)
    for shift in shifts:
        moved = other + np.array([shift, 0.0])
        a, b = shapely.linestrings(one), shapely.linestrings(moved)
        same = (
            np.abs(one[:, :, None, :] - moved[:, None, :, :]).max(axis=3) <= tolerance
        )  # (k, end of one, end of other)
        met |= shapely.dwithin(a, b, tolerance) & ~same.any(axis=(1, 2))
        for end in range(2):
            met |= ~same[:, end, :].any(axis=1) & shapely.dwithin(shapely.points(one[:, end]), b, tolerance)
            met |= ~same[:, :, end].any(axis=1) & shapely.dwithin(shapely.points(moved[:, end]), a, tolerance)
    return met


def _crossing_segments(begin: NDArray, end: NDArray) -> NDArray:
    """Pairs ``(k, 2)`` of the segments ``begin -> end`` that cross each other in the plane they are drawn in.

    Unit vectors are drawn by longitude and the sine of the latitude, each segment the short way around. Segments that
    end on a pole, and segments without a finite position, are left out.
    """
    if begin.shape[1] == 3:
        keep = np.flatnonzero((np.abs(begin[:, 2]) < 1.0 - _ON_POLE) & (np.abs(end[:, 2]) < 1.0 - _ON_POLE))
        x0 = np.arctan2(begin[keep, 1], begin[keep, 0])
        x1 = np.arctan2(end[keep, 1], end[keep, 0])
        turn = 2.0 * np.pi
        x1 = x1 + turn * np.round((x0 - x1) / turn)
        u, v = np.column_stack([x0, begin[keep, 2]]), np.column_stack([x1, end[keep, 2]])
        # a segment across longitude 180 is drawn on both sides of it
        over = np.flatnonzero(np.abs(x1) > np.pi)
        shift = np.column_stack([-turn * np.sign(x1[over]), np.zeros(len(over))])
        u, v = np.vstack([u, u[over] + shift]), np.vstack([v, v[over] + shift])
        keep = np.concatenate([keep, keep[over]])
    else:
        keep = np.flatnonzero(np.isfinite(begin).all(axis=1) & np.isfinite(end).all(axis=1))
        u, v = begin[keep], end[keep]
    n = len(u)
    pairs = plane.crossing_edges(np.vstack([u, v]), np.arange(n), np.arange(n, 2 * n))
    return keep[pairs]
