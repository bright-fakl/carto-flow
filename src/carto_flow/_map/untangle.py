"""Points on edges whose straight segments cross where the edges do not.

A computation draws straight segments between the points of an edge, while the input means another line: the shortest
path for longitude and latitude, the straight line of its own coordinates for a projected input. Where two segments of
different edges cross and the two edges do not meet in the input, both edges are cut into more pieces on the line that
is meant, until no such crossing is left. Edges of different regions whose meant lines cross get no points, since the
regions overlap however many they get, and are reported. Points of the input within the tolerance of each other are one
point, and two edges with the same ends one line: no number of points separates lines that differ by less than the
coordinates resolve. The map on the sphere, the conversion to a flat projection and the polygons of a result of the
sphere share this. In a result the meant lines are
the shortest paths, also where the drawn lines are straight in longitude and latitude.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..geo_utils.crossings import SegmentGrid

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
    drawn: Callable[[], NDArray] | None = None,
    paths_cross: Callable[[NDArray], NDArray] | None = None,
    given_meet: bool = True,
    around: float | None = None,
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
        Drawn positions of the ends of the edges: unit vectors on the sphere (drawn by longitude and the sine of the
        latitude), longitudes and latitudes, or points of the plane.
    given : numpy.ndarray
        ``(n, 2, 2)`` ends of the edges in the coordinates of the input, where an edge is a straight line. Two edges
        that cross or touch there, other than at a shared end, may cross as drawn.
    geographic : bool
        *given* is in longitude and latitude, and every edge goes the short way around.
    tolerance : float
        Distance in the units of *given* up to which points are one point and edges touch.
    drawn : callable, optional
        ``drawn()`` gives the mask of the edges that are drawn as connected lines; others take no part. It is called only
        if segments cross.
    paths_cross : callable, optional
        ``paths_cross(pairs)`` marks the ``(k, 2)`` pairs of edges that get no points: edges of different regions
        whose meant lines cross, so that the regions overlap however many points they get.
    given_meet : bool
        Edges that cross or touch in *given* may cross as drawn. False where *given* holds the drawn lines themselves,
        as when the meant lines are not straight in the coordinates of the input; only two edges with the same ends then
        may.
    around : float or None
        For drawn positions in the plane whose first coordinate repeats, the length after which it does (360 for
        longitudes): every segment goes the short way around.

    Returns
    -------
    pieces : numpy.ndarray
        Pieces of every edge. Edges that still cross after :data:`REFINEMENTS` doublings keep those given.
    unresolved : numpy.ndarray
        ``(k, 2)`` pairs of edges that still cross, or whose meant lines cross.
    """
    n = len(pieces)
    start_pieces = pieces
    between: list[NDArray] = [np.empty((0, begin.shape[1]))] * n

    def cut(edges: NDArray) -> None:
        edges = edges[pieces[edges] > 1]
        if len(edges):
            start, position = inner(edges, pieces[edges])
            for k, e in enumerate(edges.tolist()):
                between[e] = position[start[k] : start[k + 1]]

    def crossing(changed: NDArray | None, used: NDArray | None) -> NDArray:
        """Pairs of edges whose segments cross, with *changed* only those with one of these edges."""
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

        segments = np.arange(first[-1]) if used is None else np.flatnonzero(used[of_edge])
        marked = None
        if changed is not None:
            moved = np.zeros(n, dtype=bool)
            moved[changed] = True
            marked = moved[of_edge[segments]]
        found = _crossing_segments(u[segments], v[segments], marked, around)
        pairs = np.sort(of_edge[segments[found]], axis=1)
        return np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)

    cut(np.arange(n))
    pairs = crossing(None, None)
    if not len(pairs):  # nothing to do for input without crossings
        return pieces, pairs
    used = None if drawn is None else drawn()
    begin, end = _one_point(begin, end, given, geographic, tolerance)
    pairs = crossing(None, used)

    changed: NDArray = np.zeros(0, dtype=np.int64)
    exempt: dict[tuple[int, int], bool] = {}
    hopeless: dict[tuple[int, int], bool] = {}
    for refinement in range(REFINEMENTS + 1):
        if refinement:
            cut(changed)
            # only edges that got points can cross where nothing had to be done before
            pairs = crossing(changed, used)
        new = [pair for pair in map(tuple, pairs.tolist()) if pair not in exempt]
        if new:
            if given_meet:
                met = _meet(given[[i for i, _ in new]], given[[j for _, j in new]], geographic, tolerance)
            else:
                met = _same_line(given[[i for i, _ in new]], given[[j for _, j in new]], tolerance)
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


def _one_point(
    begin: NDArray, end: NDArray, given: NDArray, geographic: bool, tolerance: float
) -> tuple[NDArray, NDArray]:
    """*begin* and *end* with one position for the ends that are within *tolerance* of each other in the input.

    Edges that start at such ends would otherwise cross there, by the last digits of their coordinates. Ends that the
    map draws apart, as on the two sides of its outline, keep their positions.
    """
    ends = given.reshape(-1, 2).copy()
    if geographic:  # the two sides of longitude 180 are one place
        ends[ends[:, 0] > 180.0 - tolerance, 0] -= 360.0
    # most ends are shared by several edges: the search is over the distinct ones
    number, same = np.unique(ends[:, 0] + 1j * ends[:, 1], return_inverse=True)
    same = same.ravel()
    distinct = np.column_stack([number.real, number.imag])
    close = cKDTree(distinct).query_pairs(tolerance, output_type="ndarray")
    if not len(close) and len(distinct) == len(ends):
        return begin, end
    graph = coo_matrix((np.ones(len(close)), (close[:, 0], close[:, 1])), shape=(len(distinct), len(distinct)))
    label = connected_components(graph, directed=False)[1][same]
    _, first = np.unique(label, return_index=True)
    drawn = np.stack([begin, end], axis=1).reshape(len(ends), -1)
    other = drawn[first[label]]
    # one point of the input differs by its last digits in the map; the two sides of an outline are far apart
    size = np.abs(drawn[np.isfinite(drawn)]).max(initial=0.0)
    with np.errstate(invalid="ignore"):
        near = np.linalg.norm(drawn - other, axis=1) <= 1e-6 * size
    out = np.where(near[:, None], other, drawn).reshape(len(given), 2, -1)
    return out[:, 0], out[:, 1]


def _same_line(one: NDArray, other: NDArray, tolerance: float) -> NDArray:
    """Whether the edges of two stacks ``(k, 2, 2)`` have the same ends, one way or the other."""
    same = np.abs(one[:, :, None, :] - other[:, None, :, :]).max(axis=3) <= tolerance  # (k, end of one, end of other)
    return np.asarray(same.any(axis=2).all(axis=1) & same.any(axis=1).all(axis=1))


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
        met |= _same_line(one, moved, tolerance)
        met |= shapely.dwithin(a, b, tolerance) & ~same.any(axis=(1, 2))
        for end in range(2):
            met |= ~same[:, end, :].any(axis=1) & shapely.dwithin(shapely.points(one[:, end]), b, tolerance)
            met |= ~same[:, :, end].any(axis=1) & shapely.dwithin(shapely.points(moved[:, end]), a, tolerance)
    return met


def _crossing_segments(
    begin: NDArray, end: NDArray, marked: NDArray | None = None, around: float | None = None
) -> NDArray:
    """Pairs ``(k, 2)`` of the segments ``begin -> end`` that cross each other in the plane they are drawn in.

    Unit vectors are drawn by longitude and the sine of the latitude. They, and positions of the plane whose first
    coordinate repeats after *around*, are drawn each segment the short way around. Unit vectors on a pole have no longitude: their segments
    are left out, as are segments without a finite position. With *marked*, only pairs with a marked
    segment are searched.
    """
    keep: NDArray
    turn: float | None = None
    if begin.shape[1] == 3:
        keep = np.flatnonzero((np.abs(begin[:, 2]) < 1.0 - _ON_POLE) & (np.abs(end[:, 2]) < 1.0 - _ON_POLE))
        x0 = np.arctan2(begin[keep, 1], begin[keep, 0])
        x1 = np.arctan2(end[keep, 1], end[keep, 0])
        u, v = np.column_stack([x0, begin[keep, 2]]), np.column_stack([x1, end[keep, 2]])
        turn = 2.0 * np.pi
    else:
        keep = np.flatnonzero(np.isfinite(begin).all(axis=1) & np.isfinite(end).all(axis=1))
        u, v = begin[keep], end[keep]
        if around is not None:
            u, v, turn = u.copy(), v.copy(), around
    if turn is not None:
        v[:, 0] += turn * np.round((u[:, 0] - v[:, 0]) / turn)
        # a segment across longitude 180 is drawn on both sides of it
        over = np.flatnonzero(np.abs(v[:, 0]) > turn / 2.0)
        shift = np.column_stack([-turn * np.sign(v[over, 0]), np.zeros(len(over))])
        u, v = np.vstack([u, u[over] + shift]), np.vstack([v, v[over] + shift])
        keep = np.concatenate([keep, keep[over]])
    if not len(u):
        return np.zeros((0, 2), dtype=np.int64)
    ends = np.empty((2 * len(u), 2))
    ends[0::2], ends[1::2] = u, v
    starts: NDArray = np.arange(0, 2 * len(u), 2)
    if marked is not None:
        # segments that cross share a cell of the grid
        near = np.flatnonzero(SegmentGrid(ends, starts=starts).neighborhood(marked[keep], margin=0))
        keep, starts = keep[near], starts[near]
        if not len(keep):
            return np.zeros((0, 2), dtype=np.int64)
    return keep[SegmentGrid(ends, starts=starts).crossing_pairs()]
