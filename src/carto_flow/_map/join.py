"""Join the borders of a map where neighbors touch without sharing points.

An edge that one ring uses is *open*: it is coast, or a border that the two neighbors store differently. An edge that
two rings use is complete: it takes no points. Joining works on the open edges and their points, and on edges that are
shorter than the tolerance:

1. Points within the tolerance become one point. All points of a group are within the tolerance of each other, so
   chains of near points do not merge into one. Two points of one region join only along an edge of that region, so
   that the walls of a needle or of a narrow neck are not joined to themselves.
2. A point that lies on an open edge is inserted into it. An open edge has one ring, so each edge is divided once.
   A region that runs along the edge on the same side as the edge's region overlaps it and is not joined.
3. Repeated points and spurs (a, b, a) are removed from the rings.

A strait or a gap narrower than the tolerance looks like a border that is stored twice, and is closed.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from .map import Map
from .plane import following

__all__ = ["join", "join_steps"]


def join(map_: Map, tolerance: float) -> Map:
    """The map with neighbors that touch without sharing points joined.

    *tolerance* is a distance in the units of the points (radians on the sphere). Points that are not used any more
    stay in :attr:`Map.points`, and the layout of the input is dropped, since the rings no longer follow it.
    """
    points, vertices, inserts = join_steps(map_, tolerance)
    offsets = map_.ring_offsets
    rings = []
    for i in range(len(offsets) - 1):
        ids: list[int] = []
        for k in range(offsets[i], offsets[i + 1]):
            ids.append(int(vertices[k]))
            ids += inserts.get(int(k), [])
        rings.append(_without_spurs(ids))
    return replace(
        map_,
        points=points,
        ring_vertices=np.array([v for r in rings for v in r], dtype=np.int64),
        ring_offsets=np.concatenate([[0], np.cumsum([len(r) for r in rings])]).astype(np.int64),
        layout=None,
    )


def join_steps(
    map_: Map, tolerance: float, *, mismatches_only: bool = False, anchors: NDArray | None = None
) -> tuple[NDArray, NDArray, dict[int, list[int]]]:
    """What :func:`join` does, before the rings are put together.

    Returns the points, for every entry of :attr:`Map.ring_vertices` the point that it is now, and the points to insert
    after it, by position in :attr:`Map.ring_vertices`.

    With *mismatches_only*, only places where the borders of two regions differ change: a short edge that two rings use
    is left; points become one only where two of them belong to regions of which neither has the other's, so that the
    points of a coast that no neighbor reaches stay apart; and a region does not get a point that it has already.

    With *anchors*, a mask of the points, a group that holds such a point gets its position instead of the mean.
    """
    offsets = map_.ring_offsets
    ring = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    region = map_.ring_region
    points, vertices = _join_points(map_, ring, region, tolerance, mismatches_only, anchors)
    inserts = _insert_points(map_.surface, points, vertices, offsets, region, tolerance, mismatches_only)
    return points, vertices, inserts


def _open_edges(a: NDArray, b: NDArray) -> NDArray:
    """Which of the edges ``a -> b`` no other edge runs along."""
    ends = np.column_stack([np.minimum(a, b), np.maximum(a, b)])
    _, edge, count = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    return (a != b) & (count[edge.ravel()] == 1)


def _join_points(
    map_: Map,
    ring: NDArray,
    region: NDArray,
    tolerance: float,
    mismatches_only: bool,
    anchors: NDArray | None,
) -> tuple[NDArray, NDArray]:
    """The points and the ring vertices with the near points of the open and the short edges made one."""
    points = map_.points
    a = map_.ring_vertices
    b = a[following(map_.ring_offsets)]
    open_ = _open_edges(a, b)
    # the points of the open edges, and the two ends of every edge that is shorter than the tolerance
    at = open_
    if not mismatches_only:
        at = at | ((a != b) & (np.linalg.norm(points[b] - points[a], axis=1) <= tolerance))
    candidates = np.unique(np.concatenate([a[at], b[at]]))
    if len(candidates) < 2:
        return points, a
    pairs = candidates[cKDTree(points[candidates]).query_pairs(tolerance, output_type="ndarray")]
    if not len(pairs):
        return points, a
    # the regions of the points in question, and which of them an edge of the region connects
    near = np.zeros(len(points), dtype=bool)
    near[pairs] = True
    regions_of: defaultdict[int, set[int]] = defaultdict(set)
    for v, r in zip(a[near[a]].tolist(), region[ring[near[a]]].tolist(), strict=True):
        regions_of[v].add(r)
    both = near[a] & near[b]
    linked = set(zip(region[ring[both]].tolist(), a[both].tolist(), b[both].tolist(), strict=True))
    linked |= {(r, v, u) for r, u, v in linked}

    keys = [pairs[:, 1], pairs[:, 0], np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)]
    if mismatches_only:
        # the pairs that differ first, so that two points of one region do not take the place of a neighbor's point
        keys.append(np.array([not _differ([regions_of[p], regions_of[q]]) for p, q in pairs.tolist()]))
    order = np.lexsort(keys)

    group: dict[int, list[int]] = {}  # point -> the points of its group, a list that the members share
    for p, q in pairs[order].tolist():
        first, second = group.setdefault(p, [p]), group.setdefault(q, [q])
        if first is second:
            continue
        gap = points[first][:, None] - points[second][None]
        if np.linalg.norm(gap, axis=2).max() > tolerance:
            continue
        of_first = set().union(*(regions_of[v] for v in first))
        of_second = set().union(*(regions_of[v] for v in second))
        if not all(any((r, u, v) in linked for u in first for v in second) for r in of_first & of_second):
            continue
        first += second
        for v in second:
            group[v] = first

    label = np.arange(len(points))
    out = points.copy()
    for v, members in group.items():
        if v != members[0] or len(members) == 1:
            continue
        if mismatches_only and not _differ([regions_of[m] for m in members]):
            continue
        label[members] = v
        anchored = [] if anchors is None else [m for m in members if anchors[m]]
        if anchored:
            out[v] = points[anchored[0]]
        else:
            out[v] = map_.surface.step(points[members].mean(axis=0)[None], np.zeros((1, points.shape[1])))[0]
    return out, label[a]


def _differ(regions: list[set[int]]) -> bool:
    """Whether two of the sets of regions have neither the other in it."""
    distinct = [set(s) for s in {frozenset(s) for s in regions}]
    return any(not (p <= q or q <= p) for i, p in enumerate(distinct) for q in distinct[i + 1 :])


def _insert_points(
    surface,
    points: NDArray,
    a: NDArray,
    offsets: NDArray,
    region: NDArray,
    tolerance: float,
    mismatches_only: bool,
) -> dict[int, list[int]]:
    """The points of the open edges that lie on an open edge, in order, by the position of its first point in *a*."""
    b = a[following(offsets)]
    edge = np.flatnonzero(_open_edges(a, b))
    if not len(edge):
        return {}
    size = np.diff(offsets)
    open_points = np.unique(np.concatenate([a[edge], b[edge]]))
    start, end = points[a[edge]], points[b[edge]]
    half = 0.5 * np.linalg.norm(end - start, axis=1)
    found = cKDTree(points[open_points]).query_ball_point(0.5 * (start + end), half + 2 * tolerance)
    e = np.repeat(np.arange(len(edge)), [len(f) for f in found])
    p = open_points[np.concatenate([np.asarray(f, dtype=np.int64) for f in found])]
    keep = (p != a[edge][e]) & (p != b[edge][e])
    e, p = e[keep], p[keep]
    off, inside = surface.locate(start[e], end[e], points[p])
    keep = (off <= tolerance) & inside
    e, p = e[keep], p[keep]
    if not len(e):
        return {}

    ring = np.repeat(np.arange(len(size)), size)
    of_ring = region[ring]
    # the steps of the rings that start or end at a candidate
    candidate = np.zeros(len(points), dtype=bool)
    candidate[p] = True
    steps: defaultdict[int, list[tuple[int, int, int]]] = defaultdict(list)  # point -> (region, from, to)
    for k in np.flatnonzero((candidate[a] | candidate[b]) & (a != b)).tolist():
        u, v = int(a[k]), int(b[k])
        for point in (u, v):
            if candidate[point]:
                steps[point].append((int(of_ring[k]), u, v))

    inserts: defaultdict[int, list[int]] = defaultdict(list)
    along = np.linalg.norm(points[p] - points[a[edge][e]], axis=1)
    for k in np.lexsort((p, along, e)):
        at, point = int(edge[e[k]]), int(p[k])
        own = int(of_ring[at])
        holders = {r for r, _, _ in steps[point]}
        if mismatches_only and own in holders:
            continue  # the region has the point already
        if not holders - {own}:
            continue  # a point of the region of the edge only: a needle or a narrow neck stays
        direction = points[b[at]] - points[a[at]]
        senses = set()  # in which directions the other regions run along the edge at the point
        for r, u, v in steps[point]:
            step = points[v] - points[u]
            if r == own or np.linalg.norm(step) <= 2 * tolerance:
                continue
            away = points[v if u == point else u]
            if surface.locate(points[a[at]][None], points[b[at]][None], away[None])[0][0] <= tolerance:
                senses.add(bool(step @ direction > 0))
        if senses != {True}:
            inserts[at].append(point)
    return dict(inserts)


def _without_spurs(ids: list[int]) -> list[int]:
    """The ring without points that repeat the one before and without spurs (a, b, a)."""
    out: list[int] = []
    for v in ids:
        if out and v == out[-1]:
            continue
        if len(out) > 1 and v == out[-2]:
            out.pop()
            continue
        out.append(v)
    # the same across the end of the ring
    while len(out) > 2:
        if out[-1] == out[0] or out[-2] == out[0]:
            out.pop()
        elif out[-1] == out[1]:
            out.pop(0)
        else:
            break
    return out
