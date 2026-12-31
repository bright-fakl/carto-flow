"""Changes of the mesh topology: neighbor exchanges and the retraction of thin arms.

Problem: tension shortens borders. A border between regions A and B that has two other regions (or water) C and D at
its ends can shrink to a point; if the solver kept shrinking it, the mesh would degenerate. A thin arm of a region
has two nearly parallel boundaries that tension pulls together, and it also degenerates. Both need a change in
which regions touch, which the solver cannot make by moving vertices.

Neighbor exchange (``exchange``). A short border between A and B has C at one end and D at the other. Before, the
border runs between C and D, with A on its left and B on its right. After, A and B no longer touch: C and D meet
across a new border that crosses the old one at its middle at a right angle, with A to its left and B to its right,

          C                      C
        A | B        becomes   A --- B     (the line between the two new vertices separates C from D)
          D                      D

The engine makes the new border 1.5 times the release length (shorter if that gives an invalid mesh). At the coast, C
or D is water: a stretch of open water then reaches in between A and B.

Zip of a collapsed arm (``retract``). Tension can pull the two walls of a thin arm of a region together until the arm
has almost no width. ``find_thin_arms`` finds the stretches of boundary whose walls are closer than a width
threshold; ``retract`` replaces such a stretch by a straight chord between its two ends, and the sliver of land between
the old boundary and the chord goes to the neighbor on that side, or to water if there is none. If the two sides have
different neighbors, a new vertex at the middle of the chord is the junction of three phases.

``rings_valid`` checks that a change left valid, non-overlapping polygons.

The operations edit a list of rings ``(region, part, vertex ids)`` and append new vertices to the lists of positions
and anchors. Each returns the vertices it touched, or None if it does not apply.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import shapely

from .mesh import WATER, signed_area
from .problem import Problem


def _find_run(ring: list, run: list) -> int | None:
    """Start index in ring of the vertex sequence run, or None if ring does not contain run as consecutive vertices
    (the ring is closed, so the run may wrap around its end)."""
    if run[0] not in ring:
        return None
    start = ring.index(run[0])
    rotated = ring[start:] + ring[:start]
    return start if rotated[: len(run)] == list(run) else None


def _after_run(ring: list, run: list) -> list | None:
    """The vertices of ring that follow the sequence run, in ring order, or None if ring does not contain it.

    Example: ring [1, 2, 3, 4, 5, 6] and run [3, 4] give [5, 6, 1, 2].
    """
    start = _find_run(ring, run)
    if start is None:
        return None
    return (ring[start:] + ring[:start])[len(run) :]


def exchange(
    rings: list, positions: list, anchors: list, problem: Problem, X: np.ndarray, arc: int, offset: float
) -> set | None:
    """Neighbor exchange on a border: the two regions part, and the two phases at its ends (regions, or water and
    a region) become neighbors across a new border.

    ``arc`` is the border, ``offset`` half the length of the new border. Both new vertices lie on the perpendicular to
    the chord of the arc through the middle of the arc, one on each side of it, at distance ``offset``. The two parts of
    the arc start their rings with the new vertices (the old arc vertices are dropped), and the end parts get the new
    border inserted at their junction vertex. The new vertices are anchored where they are created, so they do not
    pull back toward the old border.
    """
    kind = problem.kind[arc]
    assert kind is not None  # noqa: S101
    left, right, k, m = kind
    ids = [int(v) for v in problem.mesh.arcs[arc]]
    first, last = ids[0], ids[-1]
    P = X[ids]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    # new vertices: the point at half of the arc length, shifted by +-offset along the normal of the chord
    middle = np.array([np.interp(s[-1] / 2, s, P[:, 0]), np.interp(s[-1] / 2, s, P[:, 1])])
    t = X[last] - X[first]
    t = t / max(np.linalg.norm(t), 1e-300)
    normal = np.array([-t[1], t[0]])  # into the left part
    m1, m2 = len(positions), len(positions) + 1
    new = []
    for region, part, ring in rings:
        ring = list(ring)
        if part in (left, right):
            # a part that loses the border: its ring starts at the new vertex on its side, then continues after the arc
            rest = _after_run(ring, ids if part == left else ids[::-1])
            if rest is None:
                return None
            ring = [m1 if part == left else m2, *rest]
        # the parts at the two ends meet across the new border m1-m2 (ring directions differ at the two ends)
        if part == k and first in ring:
            i = ring.index(first)
            ring[i : i + 1] = [m2, m1]
        if part == m and last in ring:
            i = ring.index(last)
            ring[i : i + 1] = [m1, m2]
        new.append((region, part, ring))
    rings[:] = new
    for p in (middle + offset * normal, middle - offset * normal):  # new vertices are anchored where they appear
        positions.append(p)
        anchors.append(p)
    return set(ids)


def retract(
    rings: list,
    positions: list,
    anchors: list,
    problem: Problem,
    X: np.ndarray,
    ring_index: int,
    tip: int,
    forward: list,
    backward: list,
) -> set | None:
    """Retract an arm of a part at its tip. Ring ``ring_index`` runs ... backward[-1] .. tip .. forward[-1] ...; the
    stretch between the two ends goes to the neighbors. With one neighbor, or water, on both sides the tip is cut off by
    a chord. At a junction of two neighbors a new vertex at the middle of the chord ends a new border between them.

    ``tip`` is the vertex of the tip, ``forward`` and ``backward`` the vertices from the tip along the ring in the two
    directions (each starting with the tip); the last vertex of each is where the chord is attached. Example: if the
    tip is vertex 10 and ``forward`` is [10, 11, 12] and ``backward`` is [10, 9, 8], the vertices 9, 10 and 11 are
    removed from the ring of the region (the ring then runs ... 8, 12 ...). If one neighbor lies on both sides of the
    arm, its ring also runs 12, 8 in place of 12, 11, 10, 9, 8: it gains the area of the arm. If two different
    neighbors lie on the two sides, the tip vertex stays as the end of their common border, which runs from a new
    vertex at the middle of the chord to the tip, and each takes the arm area on its side.

    With water on both sides the land of the stretch goes to water. The engine retracts only arms whose walls have
    almost met, so that land is negligible. Returns None if the rings do not contain the expected runs of vertices.
    """
    ring = rings[ring_index][2]
    owner = problem.owner
    ahead = owner.get((forward[1], forward[0]), WATER)
    behind = owner.get((backward[0], backward[1]), WATER)
    start, end = backward[-1], forward[-1]
    stretch = list(backward[::-1]) + list(forward[1:])
    # ahead and behind: what lies on the other side of the boundary just after and just before the tip (a part or WATER)
    rest = _after_run(list(ring), stretch)
    if rest is None:
        return None
    new_junction = None if ahead == behind else len(positions)
    own = [start, end, *rest] if new_junction is None else [start, new_junction, end, *rest]
    out = []
    for k, (region, p, other) in enumerate(rings):
        other = list(other)
        if k == ring_index:
            other = own
        elif ahead == behind and p == ahead and ahead != WATER:
            tail = _after_run(other, stretch[::-1])
            if tail is None:
                return None
            other = [end, start, *tail]
        elif ahead != behind and p == ahead:
            tail = _after_run(other, list(forward[::-1]))
            if tail is None:
                return None
            other = [end, new_junction, tip, *tail]
        elif ahead != behind and p == behind:
            tail = _after_run(other, list(backward))
            if tail is None:
                return None
            other = [tip, new_junction, start, *tail]
        out.append((region, p, other))
    rings[:] = out
    if new_junction is not None:
        middle = 0.5 * (X[start] + X[end])
        positions.append(middle)
        anchors.append(middle)
        anchors[tip] = np.asarray(X[tip]).copy()  # the old tip no longer pulls back toward the arm
    return set(stretch)


def retraction_parts(problem: Problem, part: int, forward: list, backward: list) -> set:
    """The parts changed by :func:`retract`: the part of the arm and the parts (not water) on the two sides of it. The
    engine tests that these remain valid polygons."""
    owner = problem.owner
    sides = (owner.get((forward[1], forward[0]), WATER), owner.get((backward[0], backward[1]), WATER))
    return {part} | {p for p in sides if p != WATER}


def find_thin_arms(problem: Problem, X: np.ndarray, width_rel: float, walk_rel: float = 0.25) -> list:
    """Collapsed arms: stretches of boundary whose two walls are closer than ``w = width_rel * sqrt(area)``, with the area
    ``problem.limit_area`` of the region.

    Only exterior rings with at least 8 vertices are examined. For every vertex of a ring, the edges of the same ring
    within distance w are candidates; an edge counts if it lies at least ``max(4 d, h)`` away along the ring (d the
    distance, h the mesh spacing), so that the neighbors of the vertex along the ring do not count, and across the
    part: the point halfway between the vertex and the edge is inside the part, or the two touch (d below h / 1000).
    Such a vertex is pinched.

    Pinched vertices form runs along the ring; a gap of more than ``h + 4 w`` along the ring between two pinched
    vertices starts a new run. A run is an arm if it is at least 2 h long along the ring and its two ends are closer
    than ``2 w + h / 2`` (the run folds back on itself). The tip is the vertex of the run farthest from the middle
    of its two ends; if the run contains junctions, the junction farthest from it. A tip where more than three phases
    meet is skipped. From the tip the walks follow the ring in both directions to the ends of the run, stopping before
    a junction and after ``walk_rel * sqrt(area)``, and the longer walk is cut to the length of the shorter.

    Returns (ring index, tip vertex, forward walk, backward walk) per arm; each walk starts at the tip.
    """
    mesh = problem.mesh
    h = problem.h
    degree = {v: len(p) for v, p in problem.phases.items()}  # number of phases around a vertex
    out = []
    for ri, (region, _, ids) in enumerate(mesh.rings):
        P = X[ids]
        # only exterior rings (counterclockwise) can have arms
        if signed_area(P) <= 0 or len(ids) < 8:
            continue
        n = len(ids)
        # s: distance along the ring to each vertex (s[k] to s[k+1] is edge k)
        width = width_rel * np.sqrt(problem.limit_area[region])
        seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        perimeter = s[-1]
        lines = shapely.linestrings(np.stack([P, np.roll(P, -1, axis=0)], axis=1))
        points = shapely.points(P)
        # all (vertex, edge) pairs of this ring that are closer than the width
        qi, qe = shapely.STRtree(lines).query(points, predicate="dwithin", distance=width)
        if len(qi) == 0:
            continue
        d = shapely.distance(points[qi], lines[qe])
        # distance along the ring from the vertex to the middle of the edge
        along = np.abs(((s[qi] - (s[qe] + 0.5 * seg[qe]) + perimeter / 2) % perimeter) - perimeter / 2)
        ok = along > np.maximum(4 * d, h)
        qi, qe, d = qi[ok], qe[ok], d[ok]
        if len(qi) == 0:
            continue
        # the closest point on each edge; the pair is across the part if the point halfway lies inside the polygon
        near = shapely.get_coordinates(shapely.shortest_line(points[qi], lines[qe]))[1::2]
        middle = 0.5 * (P[qi] + near)
        inside = shapely.contains_xy(shapely.Polygon(P), middle[:, 0], middle[:, 1]) | (d < 1e-3 * h)
        pinched = np.zeros(n, bool)
        pinched[qi[inside]] = True
        if not pinched.any() or pinched.all():
            continue
        # runs of pinched vertices around the ring, starting after the largest gap
        idx = np.where(pinched)[0]
        start = idx[np.argmax(np.diff(np.concatenate([idx, [idx[0] + n]])))] + 1
        runs: list = []
        current: list = []
        last = 0.0
        for k in ((start + t) % n for t in range(n)):
            if not pinched[k]:
                continue
            if current and ((s[k] - last) % perimeter) > h + 4 * width:
                runs.append(current)
                current = []
            current.append(k)
            last = s[k]
        if current:
            runs.append(current)
        for run in runs:
            # a and b: first and last vertex of the run; an arm is a run of some length that folds back on itself
            a, b = run[0], run[-1]
            if (s[b] - s[a]) % perimeter < 2 * h or not np.linalg.norm(P[a] - P[b]) < 2 * width + 0.5 * h:
                continue
            base = 0.5 * (P[a] + P[b])  # middle of the two ends: where the arm joins the rest of the region
            ks = [(a + t) % n for t in range(((b - a) % n) + 1)]
            junctions = [k for k in ks if degree.get(int(ids[k]), 2) >= 3]
            tip = max(junctions or ks, key=lambda k: np.linalg.norm(P[k] - base))
            if degree.get(int(ids[tip]), 2) > 3:
                continue
            cap = walk_rel * np.sqrt(problem.limit_area[region])
            walks = []
            # follow the ring from the tip to each end of the run; stop at a junction or when the walk is too long
            for direction, end in ((1, b), (-1, a)):
                walk = [int(ids[tip])]
                k = tip
                travelled = 0.0
                while k != end:
                    k2 = (k + direction) % n
                    travelled += float(np.linalg.norm(P[k2] - P[k]))
                    if degree.get(int(ids[k2]), 2) >= 3 or travelled > cap:
                        break
                    walk.append(int(ids[k2]))
                    k = k2
                walks.append(walk)
            # equal reach on both walls: cut the longer walk to the length of the shorter one
            reached = [np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(X[w], axis=0), axis=1))]) for w in walks]
            reach = min(reached[0][-1], reached[1][-1])
            forward, backward = (
                w[: max(2, int(np.searchsorted(r, reach * 1.0001)))] for w, r in zip(walks, reached, strict=True)
            )
            if len(forward) > 1 and len(backward) > 1:
                out.append((ri, int(ids[tip]), forward, backward))
    return out


def rings_valid(rings: list, X: np.ndarray, parts: Collection) -> bool:
    """Whether the polygons of ``parts`` are valid and do not overlap each other.

    Each part must have exactly one exterior ring; overlaps below 1e-9 of the mean part area are ignored. The engine
    uses it to reject a topology change that would produce an invalid mesh.
    """
    polygons: dict = {}
    for _, part, ids in rings:
        if part not in parts:
            continue
        if len(ids) < 3:
            return False
        polygons.setdefault(part, []).append(X[ids])
    geoms = []
    for loops in polygons.values():
        exterior = [c for c in loops if signed_area(c) > 0]
        if len(exterior) != 1:
            return False
        g = shapely.Polygon(exterior[0], [c for c in loops if signed_area(c) <= 0])
        if not g.is_valid:
            return False
        geoms.append(g)
    g = np.asarray(geoms, dtype=object)
    i, j = shapely.STRtree(g).query(g, predicate="intersects")
    i, j = i[i < j], j[i < j]
    if len(i) == 0:
        return True
    return bool(np.all(shapely.area(shapely.intersection(g[i], g[j])) <= 1e-9 * np.mean(shapely.area(g))))
